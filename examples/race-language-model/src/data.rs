//! Reproducible local tokenizer and document windows for the miniature model.
//!
//! Split version 1 orders documents by the SHA-256 of the eight seed bytes in little-endian
//! order followed by the UTF-8 document ID. Equal digests sort by ID. The last `max(1, N/10)`
//! documents form the test split when `N >= 3`. The same count immediately before test forms
//! validation when `N >= 2`. The remaining documents form training. Rows within a split are
//! ordered by document rank and then by zero-based token offset in the framed document.

use burn::serde::{Deserialize, Serialize};
use burn_pack::AtomicFile;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    error::Error,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

const SCHEMA_VERSION: u32 = 1;
const TOKENIZER_KIND: &str = "whitespace";
const SPLITS: [(&str, &str); 3] = [
    ("train", "train.jsonl"),
    ("validation", "validation.jsonl"),
    ("test", "test.jsonl"),
];

/// Default seed for document assignment.
pub const DEFAULT_SEED: u64 = 0;
/// Default maximum number of next-token targets per window.
pub const DEFAULT_WINDOW: usize = 64;

/// Local data preparation options and optional caller-declared corpus provenance.
pub struct PrepareOptions<'a> {
    /// Seed for the document split.
    pub seed: u64,
    /// Maximum number of next-token targets per window.
    pub window: usize,
    /// Source revision, if known.
    pub source_revision: Option<&'a str>,
    /// Source license, if known.
    pub source_license: Option<&'a str>,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct SpecialIds {
    pad: u32,
    bos: u32,
    eos: u32,
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct TokenizerFile {
    schema_version: u32,
    kind: String,
    vocabulary: Vec<String>,
    special_ids: SpecialIds,
}

struct Tokenizer {
    ids: HashMap<String, u32>,
    special_ids: SpecialIds,
}

impl Tokenizer {
    fn parse(bytes: &[u8]) -> Result<Self, Box<dyn Error>> {
        let file: TokenizerFile = serde_json::from_slice(bytes)?;
        if file.schema_version != SCHEMA_VERSION || file.kind != TOKENIZER_KIND {
            return Err("expected a whitespace tokenizer with schema_version 1".into());
        }
        let size = u32::try_from(file.vocabulary.len())?;
        let special_ids = file.special_ids;
        let SpecialIds { pad, bos, eos } = special_ids;
        if pad == bos || pad == eos || bos == eos || [pad, bos, eos].iter().any(|&id| id >= size) {
            return Err(
                "tokenizer PAD, BOS and EOS IDs must be distinct and in the vocabulary".into(),
            );
        }
        let mut ids = HashMap::with_capacity(file.vocabulary.len());
        for (word, id) in file.vocabulary.into_iter().zip(0..size) {
            if word.split_whitespace().next() != Some(word.as_str()) {
                return Err(
                    format!("vocabulary entry {id} must be a single nonempty token").into(),
                );
            }
            if ids.insert(word, id).is_some() {
                return Err(format!("duplicate vocabulary entry at token ID {id}").into());
            }
        }
        Ok(Self { ids, special_ids })
    }

    fn encode_document(&self, text: &str) -> Result<Vec<u32>, Box<dyn Error>> {
        let SpecialIds { pad, bos, eos } = self.special_ids;
        let mut tokens = vec![bos];
        for word in text.split_whitespace() {
            let id = *self
                .ids
                .get(word)
                .ok_or_else(|| format!("unknown token {word:?}"))?;
            if [pad, bos, eos].contains(&id) {
                return Err(format!("reserved token {word:?} in document text").into());
            }
            tokens.push(id);
        }
        tokens.push(eos);
        Ok(tokens)
    }
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct DocumentLine {
    id: String,
    text: String,
}

struct Document {
    id: String,
    tokens: Vec<u32>,
}

fn read_documents(bytes: &[u8], tokenizer: &Tokenizer) -> Result<Vec<Document>, Box<dyn Error>> {
    let mut ids = HashSet::new();
    let mut sequences = HashMap::new();
    for (index, line) in std::str::from_utf8(bytes)?.lines().enumerate() {
        let number = index + 1;
        let doc: DocumentLine = serde_json::from_str(line)
            .map_err(|error| format!("document line {number}: {error}"))?;
        if doc.id.trim().is_empty() {
            return Err(format!("document line {number}: ID must be nonempty").into());
        }
        if !ids.insert(doc.id.clone()) {
            return Err(format!("document line {number}: duplicate ID {:?}", doc.id).into());
        }
        let tokens = tokenizer
            .encode_document(&doc.text)
            .map_err(|error| format!("document line {number} ({:?}): {error}", doc.id))?;
        match sequences.entry(tokens) {
            Entry::Occupied(previous) => {
                return Err(format!(
                    "document line {number}: duplicate token sequence for IDs {:?} and {:?}",
                    previous.get(),
                    doc.id
                )
                .into());
            }
            Entry::Vacant(entry) => {
                entry.insert(doc.id);
            }
        }
    }
    if sequences.is_empty() {
        return Err("input contains no documents".into());
    }
    Ok(sequences
        .into_iter()
        .map(|(tokens, id)| Document { id, tokens })
        .collect())
}

fn split_key(seed: u64, id: &str) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(seed.to_le_bytes());
    hash.update(id.as_bytes());
    hash.finalize().into()
}

fn split_documents(mut documents: Vec<Document>, seed: u64) -> [Vec<Document>; 3] {
    documents.sort_by_cached_key(|doc| (split_key(seed, &doc.id), doc.id.clone()));
    let count = documents.len();
    let held_out = (count / 10).max(1);
    let test_count = if count >= 3 { held_out } else { 0 };
    let validation_count = if count >= 2 { held_out } else { 0 };
    let test = documents.split_off(count - test_count);
    let validation = documents.split_off(count - test_count - validation_count);
    [documents, validation, test]
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct Window<'a> {
    document_id: &'a str,
    start: usize,
    tokens: &'a [u32],
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct Artifact {
    file: &'static str,
    bytes: usize,
    sha256: String,
}

impl Artifact {
    fn new(file: &'static str, bytes: &[u8]) -> Self {
        Self {
            file,
            bytes: bytes.len(),
            sha256: sha256(bytes),
        }
    }
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct Source<'a> {
    format: &'static str,
    text_field: &'static str,
    sha256: String,
    bytes: usize,
    documents: usize,
    excluded_documents: usize,
    invalid_rows: usize,
    declared_revision: Option<&'a str>,
    declared_license: Option<&'a str>,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct TokenizerIdentity {
    schema_version: u32,
    kind: &'static str,
    artifact: Artifact,
    vocab_size: usize,
    special_ids: SpecialIds,
    unknown_tokens: &'static str,
    reserved_tokens_in_text: &'static str,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct SplitPolicy {
    algorithm: &'static str,
    seed: u64,
    duplicate_documents: &'static str,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct WindowPolicy {
    max_targets: usize,
    stride: usize,
    special_token_placement: &'static str,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct ShardManifest {
    name: &'static str,
    document_ids: Vec<String>,
    artifact: Artifact,
    window_count: usize,
    document_tokens: usize,
    stored_tokens: usize,
    target_tokens: usize,
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct Manifest<'a> {
    schema_version: u32,
    source: Source<'a>,
    tokenizer: TokenizerIdentity,
    split: SplitPolicy,
    window: WindowPolicy,
    splits: Vec<&'a ShardManifest>,
}

struct Shard {
    manifest: ShardManifest,
    bytes: Vec<u8>,
}

impl Shard {
    fn build(
        name: &'static str,
        file: &'static str,
        documents: Vec<Document>,
        window: usize,
        max_tokens: usize,
    ) -> Result<Self, serde_json::Error> {
        let mut bytes = Vec::new();
        let mut document_ids = Vec::with_capacity(documents.len());
        let mut window_count = 0;
        let mut document_tokens = 0;
        let mut stored_tokens = 0;
        let mut target_tokens = 0;
        for doc in documents {
            document_tokens += doc.tokens.len();
            // One token overlaps successive rows, pairing each token with its predecessor once.
            for start in (0..doc.tokens.len() - 1).step_by(window) {
                let suffix = &doc.tokens[start..];
                let tokens = &suffix[..suffix.len().min(max_tokens)];
                let row = Window {
                    document_id: &doc.id,
                    start,
                    tokens,
                };
                serde_json::to_writer(&mut bytes, &row)?;
                bytes.push(b'\n');
                window_count += 1;
                stored_tokens += tokens.len();
                target_tokens += tokens.len() - 1;
            }
            document_ids.push(doc.id);
        }
        Ok(Self {
            manifest: ShardManifest {
                name,
                document_ids,
                artifact: Artifact::new(file, &bytes),
                window_count,
                document_tokens,
                stored_tokens,
                target_tokens,
            },
            bytes,
        })
    }
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Prepare a versioned JSON manifest and split JSONL shards from local files.
///
/// Each input line is a JSON object with an `id` and `text`. The tokenizer uses case-sensitive
/// Unicode whitespace segmentation. Vocabulary indices are token IDs. Unknown spellings and
/// literal special tokens cause an error. Each document receives one BOS and one EOS, including
/// an empty document. Input is validated before publishing to a new output directory.
///
/// The manifest is the final file published and identifies the exact tokenizer and shard bytes.
/// This fixture-sized implementation holds input and serialized shards in memory.
pub fn prepare_data(
    input: &Path,
    tokenizer: &Path,
    output: &Path,
    options: &PrepareOptions<'_>,
) -> Result<PathBuf, Box<dyn Error>> {
    let max_tokens = options
        .window
        .checked_add(1)
        .filter(|_| options.window > 0)
        .ok_or("window must be positive and leave room for one extra token")?;
    let tokenizer_bytes = fs::read(tokenizer)
        .map_err(|error| format!("cannot read tokenizer '{}': {error}", tokenizer.display()))?;
    let tokenizer_data = Tokenizer::parse(&tokenizer_bytes)
        .map_err(|error| format!("invalid tokenizer '{}': {error}", tokenizer.display()))?;
    let input_bytes = fs::read(input)
        .map_err(|error| format!("cannot read input '{}': {error}", input.display()))?;
    let documents = read_documents(&input_bytes, &tokenizer_data)
        .map_err(|error| format!("invalid input '{}': {error}", input.display()))?;
    let document_count = documents.len();
    let shards = SPLITS
        .into_iter()
        .zip(split_documents(documents, options.seed))
        .map(|((name, file), docs)| Shard::build(name, file, docs, options.window, max_tokens))
        .collect::<Result<Vec<_>, _>>()?;
    let manifest = Manifest {
        schema_version: SCHEMA_VERSION,
        source: Source {
            format: "utf8_jsonl",
            text_field: "text",
            sha256: sha256(&input_bytes),
            bytes: input_bytes.len(),
            documents: document_count,
            excluded_documents: 0,
            invalid_rows: 0,
            declared_revision: options.source_revision,
            declared_license: options.source_license,
        },
        tokenizer: TokenizerIdentity {
            schema_version: SCHEMA_VERSION,
            kind: TOKENIZER_KIND,
            artifact: Artifact::new("tokenizer.json", &tokenizer_bytes),
            vocab_size: tokenizer_data.ids.len(),
            special_ids: tokenizer_data.special_ids,
            unknown_tokens: "reject",
            reserved_tokens_in_text: "reject",
        },
        split: SplitPolicy {
            algorithm: "sha256_seed_le_u64_and_utf8_id_sorted_80_10_10_minimum_held_out_v1",
            seed: options.seed,
            duplicate_documents: "reject_identical_token_sequences",
        },
        window: WindowPolicy {
            max_targets: options.window,
            stride: options.window,
            special_token_placement: "bos_once_at_document_start_eos_once_at_document_end",
        },
        splits: shards.iter().map(|shard| &shard.manifest).collect(),
    };
    let mut manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    manifest_bytes.push(b'\n');

    let mut publication = Publication::create(output)?;
    publication.write("tokenizer.json", &tokenizer_bytes)?;
    for shard in shards {
        publication.write(shard.manifest.artifact.file, &shard.bytes)?;
    }
    publication.write(
        "manifest.sha256",
        format!("{}  manifest.json\n", sha256(&manifest_bytes)).as_bytes(),
    )?;
    publication.finish(&manifest_bytes)
}

/// An exclusive directory with no accepted dataset until the manifest is published.
struct Publication<'a> {
    output: &'a Path,
    files: Vec<PathBuf>,
    complete: bool,
}

impl<'a> Publication<'a> {
    fn create(output: &'a Path) -> Result<Self, Box<dyn Error>> {
        if let Some(parent) = output.parent().filter(|path| !path.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .map_err(|error| format!("cannot create '{}': {error}", parent.display()))?;
        }
        fs::create_dir(output).map_err(|error| {
            format!(
                "cannot create new dataset directory '{}': {error}",
                output.display()
            )
        })?;
        Ok(Self {
            output,
            files: Vec::new(),
            complete: false,
        })
    }

    fn write(&mut self, name: &str, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
        let path = self.output.join(name);
        let mut file = File::create_new(&path)
            .map_err(|error| format!("cannot create '{}': {error}", path.display()))?;
        let status = write_synced(&mut file, &path, bytes);
        self.files.push(path);
        status
    }

    fn finish(mut self, bytes: &[u8]) -> Result<PathBuf, Box<dyn Error>> {
        let path = self.output.join("manifest.json");
        let (scratch, mut file) = AtomicFile::create(&path)?;
        write_synced(&mut file, &path, bytes)?;
        drop(file);
        let result = scratch.commit_new();
        // The atomic helper can publish the complete manifest before reporting a sync error.
        self.complete = result.is_ok() || fs::read(&path).is_ok_and(|existing| existing == bytes);
        result?;
        Ok(path)
    }
}

impl Drop for Publication<'_> {
    fn drop(&mut self) {
        if !self.complete {
            for path in &self.files {
                let _ = fs::remove_file(path);
            }
            let _ = fs::remove_dir(self.output);
        }
    }
}

fn write_synced(file: &mut File, path: &Path, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .map_err(|error| format!("cannot write '{}': {error}", path.display()).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKENIZER_FIXTURE: &[u8] = include_bytes!("../fixtures/tokenizer.json");
    const DOCUMENTS_FIXTURE: &[u8] = include_bytes!("../fixtures/documents.jsonl");

    #[test]
    fn fixture_tokenizer_matches_smoke_config_and_special_ids() {
        let tokenizer = Tokenizer::parse(TOKENIZER_FIXTURE).unwrap();
        assert_eq!(
            tokenizer.ids.len(),
            crate::config::RunConfig::default().model.vocab_size
        );
        let SpecialIds { pad, bos, eos } = tokenizer.special_ids;
        assert_eq!([pad, bos, eos], [0, 1, 2]);
        assert_eq!(
            tokenizer.encode_document("red\u{2003}blue").unwrap(),
            [1, 3, 4, 2]
        );
        assert!(tokenizer.encode_document("Red").is_err());
        for literal in ["<pad>", "<bos>", "<eos>"] {
            assert!(tokenizer.encode_document(literal).is_err());
        }
    }

    #[test]
    fn malformed_tokenizer_or_documents_fail() {
        for (pad, bos, eos, vocabulary) in [
            (0, 0, 2, r#"["pad","bos","eos"]"#),
            (0, 1, 9, r#"["pad","bos","eos"]"#),
            (0, 1, 2, r#"["pad","bos","eos","eos"]"#),
            (0, 1, 2, r#"["pad","bos","eos","two words"]"#),
        ] {
            let json = format!(
                r#"{{"schema_version":1,"kind":"whitespace","vocabulary":{vocabulary},"special_ids":{{"pad":{pad},"bos":{bos},"eos":{eos}}}}}"#
            );
            assert!(Tokenizer::parse(json.as_bytes()).is_err());
        }
        let tokenizer = Tokenizer::parse(TOKENIZER_FIXTURE).unwrap();
        for (jsonl, message) in [
            ("", "no documents"),
            (r#"{"text":"red"}"#, "missing field"),
            (r#"{"id":"d","text":"red","extra":1}"#, "unknown field"),
            (r#"{"id":" ","text":"red"}"#, "nonempty"),
            (
                "{\"id\":\"d\",\"text\":\"red\"}\n{\"id\":\"d\",\"text\":\"blue\"}",
                "duplicate ID",
            ),
            (
                "{\"id\":\"a\",\"text\":\"red blue\"}\n{\"id\":\"b\",\"text\":\"red  blue\"}",
                "duplicate token sequence",
            ),
        ] {
            let Err(error) = read_documents(jsonl.as_bytes(), &tokenizer) else {
                panic!("accepted malformed input: {jsonl}");
            };
            assert!(error.to_string().contains(message), "{error}");
        }
    }

    #[test]
    fn fixture_seed_divides_documents_before_windowing() {
        let tokenizer = Tokenizer::parse(TOKENIZER_FIXTURE).unwrap();
        let docs = || read_documents(DOCUMENTS_FIXTURE, &tokenizer).unwrap();
        let ids = |seed, docs| {
            split_documents(docs, seed)
                .map(|split| split.into_iter().map(|doc| doc.id).collect::<Vec<_>>())
        };
        let split_ids = ids(0, docs());
        assert_eq!(split_ids.each_ref().map(Vec::len), [16, 2, 2]);
        assert_eq!(split_ids[1], ["pattern-13", "pattern-17"]);
        assert_eq!(split_ids[2], ["pattern-07", "short-03"]);
        assert_eq!(split_ids.iter().flatten().collect::<HashSet<_>>().len(), 20);
        let mut reverse = docs();
        reverse.sort_unstable_by(|left, right| right.id.cmp(&left.id));
        assert_eq!(ids(0, reverse), split_ids);
        assert_ne!(ids(1, docs()), split_ids);
    }

    #[test]
    fn windows_pair_every_token_once_and_keep_short_tail_and_eos() {
        let documents = vec![
            Document {
                id: "long".to_owned(),
                tokens: vec![1, 3, 4, 3, 4, 2],
            },
            Document {
                id: "empty".to_owned(),
                tokens: vec![1, 2],
            },
        ];
        let shard = Shard::build("train", "train.jsonl", documents, 2, 3).unwrap();
        assert_eq!(
            std::str::from_utf8(&shard.bytes).unwrap(),
            concat!(
                "{\"document_id\":\"long\",\"start\":0,\"tokens\":[1,3,4]}\n",
                "{\"document_id\":\"long\",\"start\":2,\"tokens\":[4,3,4]}\n",
                "{\"document_id\":\"long\",\"start\":4,\"tokens\":[4,2]}\n",
                "{\"document_id\":\"empty\",\"start\":0,\"tokens\":[1,2]}\n",
            )
        );
        assert_eq!(shard.manifest.window_count, 4);
        assert_eq!(shard.manifest.document_tokens, 8);
        assert_eq!(shard.manifest.stored_tokens, 10);
        assert_eq!(shard.manifest.target_tokens, 6);
    }

    #[test]
    fn invalid_window_precedes_input_reads() {
        let absent = Path::new("unused");
        for window in [0, usize::MAX] {
            let error = prepare_data(
                absent,
                absent,
                absent,
                &PrepareOptions {
                    seed: 0,
                    window,
                    source_revision: None,
                    source_license: None,
                },
            )
            .unwrap_err();
            assert!(error.to_string().contains("window must be positive"));
        }
    }
}
