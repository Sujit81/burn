//! Reproducible local tokenizer and document windows for the miniature model.
//!
//! Split version 1 orders documents by the SHA-256 of the eight seed bytes in little-endian
//! order followed by the UTF-8 document ID. Equal digests sort by ID. The last `max(1, N/10)`
//! documents form the test split when `N >= 3`. The same count immediately before test forms
//! validation when `N >= 2`. The remaining documents form training. Rows within a split are
//! ordered by document rank and then by zero-based token offset in the framed document.
//! Manifest version 2 accepts externally split TinyStories windows and verifies its selected
//! shard incrementally. The resulting typed windows remain in memory for batching.

use burn::serde::{Deserialize, Deserializer, Serialize};
use burn_pack::AtomicFile;
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet, hash_map::Entry},
    error::Error,
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

const LOCAL_SCHEMA_VERSION: u32 = 1;
const EXTERNAL_SCHEMA_VERSION: u32 = 2;
pub(crate) const TOKENIZER_SCHEMA_VERSION: u32 = 1;
pub(crate) const TOKENIZER_KIND: &str = "whitespace";
const TOKENIZER_FILE: &str = "tokenizer.json";
const MANIFEST_FILE: &str = "manifest.json";
const MANIFEST_CHECKSUM: &str = "manifest.sha256";
const SPLIT_ALGORITHM: &str = "sha256_seed_le_u64_and_utf8_id_sorted_80_10_10_minimum_held_out_v1";
const DEDUPLICATION: &str = "reject_identical_token_sequences";
const EXTERNAL_SOURCE_FORMAT: &str = "tinystories-hf-parquet";
const EXTERNAL_SPLIT_ALGORITHM: &str = "external-presplit-v1";
const EXTERNAL_DUPLICATES: &str = "preserve-source-rows";
const EXTERNAL_SOURCE_LINEAGE: &str = "source-lineage.json";
const EXTERNAL_BYTE_BPE_CODEC: &str = "tinystories-bpe.json";
const SPECIAL_TOKEN_PLACEMENT: &str = "bos_once_at_document_start_eos_once_at_document_end";
const SPLITS: [(&str, &str); 3] = [
    ("train", "train.jsonl"),
    ("validation", "validation.jsonl"),
    ("test", "test.jsonl"),
];
const EXTERNAL_ID_PREFIXES: [&str; 3] = ["0-train-", "1-validation-", "2-test-"];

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

/// Token IDs reserved for padding and document boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct SpecialIds {
    /// Padding token.
    pub pad: u32,
    /// Beginning-of-document token.
    pub bos: u32,
    /// End-of-document token.
    pub eos: u32,
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct TokenizerFile {
    schema_version: u32,
    kind: String,
    vocabulary: Vec<String>,
    special_ids: SpecialIds,
    #[serde(default, deserialize_with = "present_string")]
    byte_bpe_sha256: Option<String>,
}

fn present_string<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    String::deserialize(deserializer).map(Some)
}

pub(crate) struct Tokenizer {
    ids: HashMap<Arc<str>, u32>,
    vocabulary: Vec<Arc<str>>,
    special_ids: SpecialIds,
    byte_bpe_sha256: Option<String>,
}

impl Tokenizer {
    pub(crate) fn parse(bytes: &[u8]) -> Result<Self, Box<dyn Error>> {
        let file: TokenizerFile = serde_json::from_slice(bytes)?;
        if file.schema_version != TOKENIZER_SCHEMA_VERSION || file.kind != TOKENIZER_KIND {
            return Err("expected a whitespace tokenizer with schema_version 1".into());
        }
        if file
            .byte_bpe_sha256
            .as_deref()
            .is_some_and(|digest| !is_sha256(digest))
        {
            return Err("tokenizer byte_bpe_sha256 must be a lowercase SHA-256 digest".into());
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
        let mut vocabulary = Vec::with_capacity(file.vocabulary.len());
        for (word, id) in file.vocabulary.into_iter().zip(0..size) {
            if word.split_whitespace().next() != Some(word.as_str()) {
                return Err(
                    format!("vocabulary entry {id} must be a single nonempty token").into(),
                );
            }
            let word: Arc<str> = Arc::from(word);
            if ids.insert(word.clone(), id).is_some() {
                return Err(format!("duplicate vocabulary entry at token ID {id}").into());
            }
            vocabulary.push(word);
        }
        Ok(Self {
            ids,
            vocabulary,
            special_ids,
            byte_bpe_sha256: file.byte_bpe_sha256,
        })
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.vocabulary.len()
    }

    pub(crate) fn special_ids(&self) -> SpecialIds {
        self.special_ids
    }

    fn encode_document(&self, text: &str) -> Result<Vec<u32>, Box<dyn Error>> {
        let mut tokens = self.encode_prompt(text)?;
        tokens.push(self.special_ids.eos);
        Ok(tokens)
    }

    pub(crate) fn encode_prompt(&self, text: &str) -> Result<Vec<u32>, Box<dyn Error>> {
        let SpecialIds { pad, bos, eos } = self.special_ids;
        let mut tokens = vec![bos];
        for word in text.split_whitespace() {
            let id = *self
                .ids
                .get(word)
                .ok_or_else(|| format!("unknown token {word:?}"))?;
            if [pad, bos, eos].contains(&id) {
                return Err(format!("reserved token {word:?} in text").into());
            }
            tokens.push(id);
        }
        Ok(tokens)
    }

    /// Resolve the text of an already selected, non-EOS token.
    pub(crate) fn completion_word(&self, id: u32) -> Result<&str, Box<dyn Error>> {
        self.vocabulary
            .get(id as usize)
            .map(AsRef::as_ref)
            .ok_or_else(|| {
                format!("generated token ID {id} is outside the tokenizer vocabulary").into()
            })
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
    let [train_count, validation_count, _] = split_counts(count);
    let test = documents.split_off(train_count + validation_count);
    let validation = documents.split_off(train_count);
    [documents, validation, test]
}

fn split_counts(count: usize) -> [usize; 3] {
    let held_out = (count / 10).max(1);
    let test_count = if count >= 3 { held_out } else { 0 };
    let validation_count = if count >= 2 { held_out } else { 0 };
    [
        count - validation_count - test_count,
        validation_count,
        test_count,
    ]
}

#[derive(Serialize)]
#[serde(crate = "burn::serde")]
struct Window<'a> {
    document_id: &'a str,
    start: usize,
    tokens: &'a [u32],
}

#[derive(Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct Artifact {
    file: String,
    bytes: usize,
    sha256: String,
}

impl Artifact {
    fn new(file: &str, bytes: &[u8]) -> Self {
        Self {
            file: file.to_owned(),
            bytes: bytes.len(),
            sha256: sha256(bytes),
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct Source {
    format: String,
    text_field: String,
    sha256: String,
    bytes: usize,
    documents: usize,
    excluded_documents: usize,
    invalid_rows: usize,
    declared_revision: Option<String>,
    declared_license: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct TokenizerIdentity {
    schema_version: u32,
    kind: String,
    artifact: Artifact,
    vocab_size: usize,
    special_ids: SpecialIds,
    unknown_tokens: String,
    reserved_tokens_in_text: String,
}

#[derive(Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct SplitPolicy {
    algorithm: String,
    seed: u64,
    duplicate_documents: String,
}

#[derive(Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct WindowPolicy {
    max_targets: usize,
    stride: usize,
    special_token_placement: String,
}

#[derive(Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct ShardManifest {
    name: String,
    document_ids: Vec<String>,
    artifact: Artifact,
    window_count: usize,
    document_tokens: usize,
    stored_tokens: usize,
    target_tokens: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
struct Manifest {
    schema_version: u32,
    source: Source,
    tokenizer: TokenizerIdentity,
    split: SplitPolicy,
    window: WindowPolicy,
    splits: Vec<ShardManifest>,
}

struct Shard {
    manifest: ShardManifest,
    bytes: Vec<u8>,
}

impl Shard {
    fn build(
        name: &str,
        file: &str,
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
                name: name.to_owned(),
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

pub(crate) fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn max_window_tokens(window: usize) -> Result<usize, &'static str> {
    window
        .checked_add(1)
        .filter(|_| window > 0)
        .ok_or("window must be positive and leave room for one extra token")
}

fn checksum_line(hash: &str) -> String {
    format!("{hash}  {MANIFEST_FILE}\n")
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
    let max_tokens = max_window_tokens(options.window)?;
    let tokenizer_bytes = fs::read(tokenizer)
        .map_err(|error| format!("cannot read tokenizer '{}': {error}", tokenizer.display()))?;
    let tokenizer_data = Tokenizer::parse(&tokenizer_bytes)
        .map_err(|error| format!("invalid tokenizer '{}': {error}", tokenizer.display()))?;
    if tokenizer_data.byte_bpe_sha256.is_some() {
        return Err("prepare-data requires a local tokenizer without byte_bpe_sha256".into());
    }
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
    let (splits, shard_bytes): (Vec<_>, Vec<_>) = shards
        .into_iter()
        .map(|shard| (shard.manifest, shard.bytes))
        .unzip();
    let manifest = Manifest {
        schema_version: LOCAL_SCHEMA_VERSION,
        source: Source {
            format: "utf8_jsonl".to_owned(),
            text_field: "text".to_owned(),
            sha256: sha256(&input_bytes),
            bytes: input_bytes.len(),
            documents: document_count,
            excluded_documents: 0,
            invalid_rows: 0,
            declared_revision: options.source_revision.map(str::to_owned),
            declared_license: options.source_license.map(str::to_owned),
        },
        tokenizer: TokenizerIdentity {
            schema_version: TOKENIZER_SCHEMA_VERSION,
            kind: TOKENIZER_KIND.to_owned(),
            artifact: Artifact::new(TOKENIZER_FILE, &tokenizer_bytes),
            vocab_size: tokenizer_data.ids.len(),
            special_ids: tokenizer_data.special_ids,
            unknown_tokens: "reject".to_owned(),
            reserved_tokens_in_text: "reject".to_owned(),
        },
        split: SplitPolicy {
            algorithm: SPLIT_ALGORITHM.to_owned(),
            seed: options.seed,
            duplicate_documents: DEDUPLICATION.to_owned(),
        },
        window: WindowPolicy {
            max_targets: options.window,
            stride: options.window,
            special_token_placement: SPECIAL_TOKEN_PLACEMENT.to_owned(),
        },
        splits,
    };
    let mut manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    manifest_bytes.push(b'\n');

    let mut publication = Publication::create(output, "dataset")?;
    publication.write(TOKENIZER_FILE, &tokenizer_bytes)?;
    for (shard, bytes) in manifest.splits.iter().zip(shard_bytes) {
        publication.write(&shard.artifact.file, &bytes)?;
    }
    publication.write(
        MANIFEST_CHECKSUM,
        checksum_line(&sha256(&manifest_bytes)).as_bytes(),
    )?;
    publication.finish(&manifest_bytes)
}

/// Prepared dataset partition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatasetSplit {
    /// Training documents.
    Train,
    /// Validation documents.
    Validation,
    /// Test documents.
    Test,
}

/// One verified, unpadded token window from a prepared shard.
#[derive(Debug, Deserialize)]
#[serde(crate = "burn::serde", deny_unknown_fields)]
pub struct PreparedWindow {
    /// Stable document identifier.
    pub document_id: String,
    /// Start offset in the complete BOS/EOS-framed document.
    pub start: usize,
    /// Window token IDs in document order.
    pub tokens: Vec<u32>,
}

impl AsRef<[u32]> for PreparedWindow {
    fn as_ref(&self) -> &[u32] {
        &self.tokens
    }
}

/// Verified dataset identity and windows for one partition.
#[derive(Debug)]
pub struct PreparedSplit {
    /// SHA-256 of the exact manifest bytes.
    pub manifest_sha256: String,
    /// SHA-256 of the exact tokenizer bytes.
    pub tokenizer_sha256: String,
    /// Number of tokenizer IDs.
    pub vocab_size: usize,
    /// Special IDs from the verified tokenizer.
    pub special_ids: SpecialIds,
    /// Maximum number of next-token targets per row.
    pub max_targets: usize,
    /// Verified rows in shard order.
    pub windows: Vec<PreparedWindow>,
}

/// Load one split from a local `manifest.json` produced by [`prepare_data`] or the external
/// TinyStories corpus preparation script.
///
/// Verifies the manifest checksum, all shard names and split assignments, and the exact
/// tokenizer and selected shard bytes. External manifests also verify the adjacent source lineage
/// and byte-BPE codec. External shard lines are read incrementally, and validated windows are
/// retained for batching.
pub fn load_prepared_split(
    manifest_path: &Path,
    split: DatasetSplit,
) -> Result<PreparedSplit, Box<dyn Error>> {
    Ok(load_prepared_split_with_tokenizer(manifest_path, split)?.0)
}

pub(crate) fn load_prepared_split_with_tokenizer(
    manifest_path: &Path,
    split: DatasetSplit,
) -> Result<(PreparedSplit, Vec<u8>), Box<dyn Error>> {
    if manifest_path.file_name().and_then(|name| name.to_str()) != Some(MANIFEST_FILE) {
        return Err("expected a prepared dataset manifest.json path".into());
    }
    let bytes = read_prepared_file(manifest_path)?;
    let manifest_sha256 = sha256(&bytes);
    let checksum = read_prepared_file(&manifest_path.with_file_name(MANIFEST_CHECKSUM))?;
    if checksum != checksum_line(&manifest_sha256).as_bytes() {
        return Err("manifest checksum mismatch".into());
    }
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    drop(bytes);
    let max_tokens = validate_manifest(&manifest)?;
    let tokenizer_bytes = read_artifact(manifest_path, &manifest.tokenizer.artifact)?;
    let tokenizer = Tokenizer::parse(&tokenizer_bytes)?;
    if manifest.tokenizer.vocab_size != tokenizer.ids.len()
        || manifest.tokenizer.special_ids != tokenizer.special_ids
    {
        return Err("manifest tokenizer vocabulary or special IDs mismatch".into());
    }
    let shard = &manifest.splits[split as usize];
    let windows = if manifest.schema_version == EXTERNAL_SCHEMA_VERSION {
        let byte_bpe_sha256 = tokenizer
            .byte_bpe_sha256
            .as_deref()
            .ok_or("external manifest tokenizer requires byte_bpe_sha256")?;
        verify_sidecar(
            &manifest_path.with_file_name(EXTERNAL_SOURCE_LINEAGE),
            &manifest.source.sha256,
        )?;
        verify_sidecar(
            &manifest_path.with_file_name(EXTERNAL_BYTE_BPE_CODEC),
            byte_bpe_sha256,
        )?;
        read_external_windows(manifest_path, shard, max_tokens, &tokenizer)?
    } else {
        if tokenizer.byte_bpe_sha256.is_some() {
            return Err("local manifest tokenizer cannot contain byte_bpe_sha256".into());
        }
        let shard_bytes = read_artifact(manifest_path, &shard.artifact)?;
        let mut lines = std::str::from_utf8(&shard_bytes)?.lines();
        read_windows(shard, max_tokens, &tokenizer, |number| {
            lines
                .next()
                .map(|line| parse_window(line.as_bytes(), &shard.artifact.file, number))
                .transpose()
        })?
    };
    Ok((
        PreparedSplit {
            manifest_sha256,
            tokenizer_sha256: manifest.tokenizer.artifact.sha256,
            vocab_size: tokenizer.ids.len(),
            special_ids: tokenizer.special_ids,
            max_targets: manifest.window.max_targets,
            windows,
        },
        tokenizer_bytes,
    ))
}

fn read_prepared_file(path: &Path) -> Result<Vec<u8>, Box<dyn Error>> {
    fs::read(path).map_err(|error| format!("cannot read '{}': {error}", path.display()).into())
}

fn read_artifact(manifest_path: &Path, artifact: &Artifact) -> Result<Vec<u8>, Box<dyn Error>> {
    let bytes = read_prepared_file(&manifest_path.with_file_name(&artifact.file))?;
    if bytes.len() != artifact.bytes || sha256(&bytes) != artifact.sha256 {
        return Err(format!("artifact size or checksum mismatch for '{}'", artifact.file).into());
    }
    Ok(bytes)
}

fn verify_sidecar(path: &Path, expected_sha256: &str) -> Result<(), Box<dyn Error>> {
    let mut hash = Sha256::new();
    File::open(path)
        .and_then(|mut file| std::io::copy(&mut file, &mut hash))
        .map_err(|error| format!("cannot read '{}': {error}", path.display()))?;
    if format!("{:x}", hash.finalize()) != expected_sha256 {
        return Err(format!("checksum mismatch for '{}'", path.display()).into());
    }
    Ok(())
}

fn is_sha256(hash: &str) -> bool {
    hash.len() == 64
        && hash
            .bytes()
            .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
}

fn validate_manifest(manifest: &Manifest) -> Result<usize, Box<dyn Error>> {
    let source = &manifest.source;
    let tokenizer = &manifest.tokenizer;
    let window = &manifest.window;
    let (source_format, algorithm, duplicate_documents) = match manifest.schema_version {
        LOCAL_SCHEMA_VERSION => ("utf8_jsonl", SPLIT_ALGORITHM, DEDUPLICATION),
        EXTERNAL_SCHEMA_VERSION => (
            EXTERNAL_SOURCE_FORMAT,
            EXTERNAL_SPLIT_ALGORITHM,
            EXTERNAL_DUPLICATES,
        ),
        _ => return Err("unsupported prepared manifest schema_version".into()),
    };
    if source.format != source_format
        || source.text_field != "text"
        || !is_sha256(&source.sha256)
        || source.documents == 0
        || source.invalid_rows != 0
        || source.excluded_documents != 0
        || manifest.split.algorithm != algorithm
        || manifest.split.duplicate_documents != duplicate_documents
        || window.special_token_placement != SPECIAL_TOKEN_PLACEMENT
        || window.stride != window.max_targets
    {
        return Err("invalid prepared manifest source, split or window policy".into());
    }
    let max_tokens = max_window_tokens(window.max_targets)?;
    if tokenizer.schema_version != TOKENIZER_SCHEMA_VERSION
        || tokenizer.kind != TOKENIZER_KIND
        || tokenizer.artifact.file != TOKENIZER_FILE
        || !is_sha256(&tokenizer.artifact.sha256)
        || tokenizer.unknown_tokens != "reject"
        || tokenizer.reserved_tokens_in_text != "reject"
    {
        return Err("invalid prepared manifest tokenizer metadata".into());
    }
    if manifest.splits.len() != SPLITS.len() {
        return Err("prepared manifest must contain the train, validation and test shards".into());
    }
    for (shard, (name, file)) in manifest.splits.iter().zip(SPLITS) {
        if shard.name != name || shard.artifact.file != file || !is_sha256(&shard.artifact.sha256) {
            return Err(format!("invalid prepared manifest {name} shard metadata").into());
        }
    }
    if manifest.schema_version == EXTERNAL_SCHEMA_VERSION {
        validate_external_ids(manifest)?;
    } else {
        validate_local_ids(manifest)?;
    }
    Ok(max_tokens)
}

fn validate_local_ids(manifest: &Manifest) -> Result<(), Box<dyn Error>> {
    let mut last_key = None;
    for (shard, document_count) in manifest
        .splits
        .iter()
        .zip(split_counts(manifest.source.documents))
    {
        if shard.document_ids.len() != document_count {
            return Err(format!("invalid prepared manifest {} shard metadata", shard.name).into());
        }
        for id in &shard.document_ids {
            let key = (split_key(manifest.split.seed, id), id);
            if id.trim().is_empty() || last_key.is_some_and(|last| last >= key) {
                return Err(
                    "prepared manifest document IDs must be nonempty, unique and ranked by seed"
                        .into(),
                );
            }
            last_key = Some(key);
        }
    }
    Ok(())
}

fn validate_external_ids(manifest: &Manifest) -> Result<(), Box<dyn Error>> {
    let mut remaining = manifest.source.documents;
    let mut previous = None;
    for (shard, prefix) in manifest.splits.iter().zip(EXTERNAL_ID_PREFIXES) {
        if shard.document_ids.is_empty() {
            return Err(format!("external manifest {} shard has no documents", shard.name).into());
        }
        remaining = remaining
            .checked_sub(shard.document_ids.len())
            .ok_or("external manifest document count mismatch")?;
        for id in &shard.document_ids {
            if id
                .strip_prefix(prefix)
                .is_none_or(|suffix| suffix.trim().is_empty())
                || previous.is_some_and(|last| last >= id)
            {
                return Err(format!(
                    "external manifest document IDs must have prefix {prefix:?} and be unique and sorted"
                )
                .into());
            }
            previous = Some(id);
        }
    }
    if remaining != 0 {
        return Err("external manifest document count mismatch".into());
    }
    Ok(())
}

fn read_external_windows(
    manifest_path: &Path,
    shard: &ShardManifest,
    max_tokens: usize,
    tokenizer: &Tokenizer,
) -> Result<Vec<PreparedWindow>, Box<dyn Error>> {
    let artifact = &shard.artifact;
    let path = manifest_path.with_file_name(&artifact.file);
    let file =
        File::open(&path).map_err(|error| format!("cannot read '{}': {error}", path.display()))?;
    let limit = u64::try_from(artifact.bytes)?.saturating_add(1);
    let mut reader = BufReader::new(file.take(limit));
    let mut line = Vec::new();
    let mut length = 0_usize;
    let mut hash = Sha256::new();
    let mismatch = || format!("artifact size or checksum mismatch for '{}'", artifact.file);
    let windows = read_windows(shard, max_tokens, tokenizer, |number| {
        line.clear();
        let count = reader
            .read_until(b'\n', &mut line)
            .map_err(|error| format!("cannot read '{}': {error}", path.display()))?;
        if count == 0 {
            return Ok(None);
        }
        length = length
            .checked_add(count)
            .filter(|&length| length <= artifact.bytes)
            .ok_or_else(mismatch)?;
        hash.update(&line);
        parse_window(&line, &artifact.file, number).map(Some)
    })?;
    if length != artifact.bytes || format!("{:x}", hash.finalize()) != artifact.sha256 {
        return Err(mismatch().into());
    }
    Ok(windows)
}

fn parse_window(line: &[u8], file: &str, number: usize) -> Result<PreparedWindow, Box<dyn Error>> {
    serde_json::from_slice(line).map_err(|error| format!("{file} line {number}: {error}").into())
}

fn read_windows(
    shard: &ShardManifest,
    max_tokens: usize,
    tokenizer: &Tokenizer,
    mut next_window: impl FnMut(usize) -> Result<Option<PreparedWindow>, Box<dyn Error>>,
) -> Result<Vec<PreparedWindow>, Box<dyn Error>> {
    let SpecialIds { pad, bos, eos } = tokenizer.special_ids;
    let mut documents = shard.document_ids.iter();
    let mut windows: Vec<PreparedWindow> = Vec::new();
    let mut stored_tokens = 0;
    let mut number = 1;
    while let Some(row) = next_window(number)? {
        let tokens = &row.tokens;
        if !(2..=max_tokens).contains(&tokens.len())
            || tokens
                .iter()
                .any(|&id| id as usize >= tokenizer.ids.len() || id == pad)
        {
            return Err(format!(
                "{} line {number}: invalid row length or token ID",
                shard.artifact.file
            )
            .into());
        }
        let previous = windows.last().and_then(|row| {
            row.tokens
                .last()
                .filter(|&&id| id != eos)
                .map(|&id| (row, id))
        });
        let (id, start, first) = match previous {
            Some((row, token)) => (
                &row.document_id,
                row.start
                    .checked_add(max_tokens - 1)
                    .ok_or("window offset overflow")?,
                token,
            ),
            None => (
                documents.next().ok_or("shard has an unexpected document")?,
                0,
                bos,
            ),
        };
        let last = tokens.len() - 1;
        if &row.document_id != id
            || row.start != start
            || tokens[0] != first
            || tokens[1..].contains(&bos)
            || tokens[..last].contains(&eos)
            || (tokens[last] != eos && tokens.len() != max_tokens)
        {
            return Err(format!(
                "{} line {number}: invalid document order, overlap or BOS/EOS placement",
                shard.artifact.file
            )
            .into());
        }
        stored_tokens += tokens.len();
        windows.push(row);
        number += 1;
    }
    let target_tokens = stored_tokens - windows.len();
    if documents.next().is_some()
        || windows
            .last()
            .is_some_and(|row| row.tokens.last() != Some(&eos))
        || shard.window_count != windows.len()
        || shard.stored_tokens != stored_tokens
        || shard.target_tokens != target_tokens
        || shard.document_tokens != target_tokens + shard.document_ids.len()
    {
        return Err(format!(
            "{}: incomplete documents or incorrect shard counts",
            shard.artifact.file
        )
        .into());
    }
    Ok(windows)
}

/// An exclusive directory with no accepted bundle until the manifest is published.
pub(crate) struct Publication<'a> {
    output: &'a Path,
    files: Vec<PathBuf>,
    complete: bool,
}

impl<'a> Publication<'a> {
    pub(crate) fn create(output: &'a Path, kind: &str) -> Result<Self, Box<dyn Error>> {
        if let Some(parent) = output.parent().filter(|path| !path.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .map_err(|error| format!("cannot create '{}': {error}", parent.display()))?;
        }
        fs::create_dir(output).map_err(|error| {
            format!(
                "cannot create new {kind} directory '{}': {error}",
                output.display()
            )
        })?;
        Ok(Self {
            output,
            files: Vec::new(),
            complete: false,
        })
    }

    pub(crate) fn write(&mut self, name: &str, bytes: &[u8]) -> Result<(), Box<dyn Error>> {
        let path = self.output.join(name);
        let mut file = File::create_new(&path)
            .map_err(|error| format!("cannot create '{}': {error}", path.display()))?;
        let status = write_synced(&mut file, &path, bytes);
        self.files.push(path);
        status
    }

    pub(crate) fn finish(mut self, bytes: &[u8]) -> Result<PathBuf, Box<dyn Error>> {
        let path = self.output.join(MANIFEST_FILE);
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
    use crate::batch::{InputMode, TokenBatcher};
    use crate::{config::RunConfig, model::Decoder};
    use burn::tensor::Device;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const TOKENIZER_FIXTURE: &[u8] = include_bytes!("../fixtures/tokenizer.json");
    const DOCUMENTS_FIXTURE: &[u8] = include_bytes!("../fixtures/documents.jsonl");

    struct PreparedFixture(PathBuf);

    impl PreparedFixture {
        fn create() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let directory = loop {
                let index = NEXT.fetch_add(1, Ordering::Relaxed);
                let path =
                    std::env::temp_dir().join(format!("race-c03-{}-{index}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => break path,
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("cannot create fixture directory: {error}"),
                }
            };
            let fixture = Self(directory);
            let inputs = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
            prepare_data(
                &inputs.join("documents.jsonl"),
                &inputs.join(TOKENIZER_FILE),
                &fixture.0.join("prepared"),
                &PrepareOptions {
                    seed: 0,
                    window: 4,
                    source_revision: None,
                    source_license: None,
                },
            )
            .unwrap();
            fixture
        }

        fn path(&self, file: &str) -> PathBuf {
            self.0.join("prepared").join(file)
        }

        fn write_manifest(&self, bytes: &[u8]) {
            fs::write(self.path(MANIFEST_FILE), bytes).unwrap();
            fs::write(self.path(MANIFEST_CHECKSUM), checksum_line(&sha256(bytes))).unwrap();
        }

        fn load_test(&self) -> Result<PreparedSplit, Box<dyn Error>> {
            load_prepared_split(&self.path(MANIFEST_FILE), DatasetSplit::Test)
        }

        fn install_external(&self) -> Manifest {
            let mut manifest: Manifest =
                serde_json::from_slice(&fs::read(self.path(MANIFEST_FILE)).unwrap()).unwrap();
            manifest.schema_version = EXTERNAL_SCHEMA_VERSION;
            manifest.source.format = EXTERNAL_SOURCE_FORMAT.to_owned();
            manifest.source.documents = 6;
            let lineage = b"{\"revision\":\"test-fixture\"}\n";
            fs::write(self.path(EXTERNAL_SOURCE_LINEAGE), lineage).unwrap();
            manifest.source.sha256 = sha256(lineage);
            manifest.split.algorithm = EXTERNAL_SPLIT_ALGORITHM.to_owned();
            manifest.split.duplicate_documents = EXTERNAL_DUPLICATES.to_owned();
            let mut tokenizer: serde_json::Value =
                serde_json::from_slice(TOKENIZER_FIXTURE).unwrap();
            let codec = b"{\"model\":{\"type\":\"BPE\"}}\n";
            fs::write(self.path(EXTERNAL_BYTE_BPE_CODEC), codec).unwrap();
            tokenizer["byte_bpe_sha256"] = serde_json::json!(sha256(codec));
            let bytes = serde_json::to_vec(&tokenizer).unwrap();
            fs::write(self.path(TOKENIZER_FILE), &bytes).unwrap();
            manifest.tokenizer.artifact = Artifact::new(TOKENIZER_FILE, &bytes);
            for ((shard, (name, file)), prefix) in manifest
                .splits
                .iter_mut()
                .zip(SPLITS)
                .zip(EXTERNAL_ID_PREFIXES)
            {
                let documents = (0..2)
                    .map(|index| Document {
                        id: format!("{prefix}{index:04}"),
                        tokens: vec![1, 3, 4, 3, 4, 2],
                    })
                    .collect();
                let built = Shard::build(name, file, documents, 4, 5).unwrap();
                fs::write(self.path(file), built.bytes).unwrap();
                *shard = built.manifest;
            }
            self.write_manifest(&serde_json::to_vec(&manifest).unwrap());
            manifest
        }
    }

    impl Drop for PreparedFixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn prepared_fixture_loads_and_collates() {
        let fixture = PreparedFixture::create();
        let split = fixture.load_test().unwrap();
        let device = Device::flex();
        assert_eq!(split.tokenizer_sha256, sha256(TOKENIZER_FIXTURE));
        assert_eq!(split.vocab_size, 64);
        assert_eq!(
            split.special_ids,
            SpecialIds {
                pad: 0,
                bos: 1,
                eos: 2
            }
        );
        assert_eq!(split.max_targets, 4);
        assert_eq!(split.windows.len(), 4);
        assert_eq!(split.windows[1].document_id, "pattern-07");
        assert_eq!(split.windows[1].start, 4);
        assert_eq!(split.windows[1].tokens, [6, 5, 6, 5, 6]);
        let batch = TokenBatcher {
            width: split.max_targets,
            vocab_size: split.vocab_size,
            pad_id: split.special_ids.pad,
            input_mode: InputMode::Paired,
        }
        .collate(&split.windows, &device)
        .unwrap();
        assert_eq!(batch.inputs.dims(), [4, 4]);
        assert_eq!((batch.input_count, batch.supervised_count), (11, 11));
        let inputs = batch.inputs.to_data().try_to_vec::<i32>().unwrap();
        let targets = batch.targets.to_data().try_to_vec::<i32>().unwrap();
        assert_eq!(&inputs[4..8], &[6, 5, 6, 5]);
        assert_eq!(&targets[4..8], &[5, 6, 5, 6]);
        assert_eq!(&inputs[12..], &[1, 5, 0, 0]);
        assert_eq!(&targets[12..], &[5, 2, 0, 0]);

        let config = RunConfig::default();
        assert_eq!(config.model.vocab_size, split.vocab_size);
        let decoder = Decoder::init(&config, &device, 42, 99).unwrap();
        let logits = decoder
            .forward(batch.inputs, Some(&batch.input_validity), 0)
            .unwrap();
        assert_eq!(logits.dims(), [4, 4, split.vocab_size]);
        let values = logits.to_data().try_to_vec::<f32>().unwrap();
        let validity = batch.input_validity.to_data().try_to_vec::<bool>().unwrap();
        for (row, valid) in values.chunks_exact(split.vocab_size).zip(validity) {
            assert!(row.iter().all(|value| value.is_finite()));
            assert_eq!(row.iter().any(|value| *value != 0.0), valid);
        }
    }

    #[test]
    fn split_reader_rejects_corruption_and_checks_only_selected_shard_body() {
        let fixture = PreparedFixture::create();
        let manifest = fs::read(fixture.path(MANIFEST_FILE)).unwrap();
        fs::write(
            fixture.path(MANIFEST_FILE),
            [manifest.as_slice(), b"\n"].concat(),
        )
        .unwrap();
        assert!(
            fixture
                .load_test()
                .unwrap_err()
                .to_string()
                .contains("manifest checksum")
        );
        fixture.write_manifest(&manifest);

        fs::write(fixture.path("train.jsonl"), b"changed").unwrap();
        assert!(fixture.load_test().is_ok());
        let error =
            load_prepared_split(&fixture.path(MANIFEST_FILE), DatasetSplit::Train).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("checksum mismatch for 'train.jsonl'")
        );
        fs::write(fixture.path("test.jsonl"), b"changed").unwrap();
        assert!(
            fixture
                .load_test()
                .unwrap_err()
                .to_string()
                .contains("checksum mismatch for 'test.jsonl'")
        );
        fs::write(fixture.path(TOKENIZER_FILE), b"changed").unwrap();
        assert!(
            fixture
                .load_test()
                .unwrap_err()
                .to_string()
                .contains("checksum mismatch for 'tokenizer.json'")
        );
    }

    #[test]
    fn split_reader_checks_schema_and_rows_even_with_matching_checksums() {
        let fixture = PreparedFixture::create();
        let manifest: serde_json::Value =
            serde_json::from_slice(&fs::read(fixture.path(MANIFEST_FILE)).unwrap()).unwrap();
        for (key, value, error) in [
            ("schema_version", serde_json::json!(3), "schema_version"),
            (
                "schema_version",
                serde_json::json!(2),
                "source, split or window policy",
            ),
            ("unexpected", serde_json::json!(true), "unknown field"),
        ] {
            let mut changed = manifest.clone();
            changed[key] = value;
            fixture.write_manifest(&serde_json::to_vec(&changed).unwrap());
            assert!(fixture.load_test().unwrap_err().to_string().contains(error));
        }
        let mut changed = manifest.clone();
        changed["splits"][2]["artifact"]["file"] = serde_json::json!("../test.jsonl");
        fixture.write_manifest(&serde_json::to_vec(&changed).unwrap());
        assert!(
            fixture
                .load_test()
                .unwrap_err()
                .to_string()
                .contains("test shard metadata")
        );

        let original = fs::read_to_string(fixture.path("test.jsonl")).unwrap();
        for (before, after, expected_error) in [
            ("[1,5,6,5,6]", "[1,64,6,5,6]", "row length or token ID"),
            ("[1,5,6,5,6]", "[1]", "row length or token ID"),
            ("[6,5,6,5,6]", "[5,5,6,5,6]", "order, overlap or BOS/EOS"),
        ] {
            assert!(original.contains(before));
            let changed_rows = original.replacen(before, after, 1);
            fs::write(fixture.path("test.jsonl"), &changed_rows).unwrap();
            let mut changed = manifest.clone();
            changed["splits"][2]["artifact"]["bytes"] = serde_json::json!(changed_rows.len());
            changed["splits"][2]["artifact"]["sha256"] =
                serde_json::json!(sha256(changed_rows.as_bytes()));
            fixture.write_manifest(&serde_json::to_vec(&changed).unwrap());
            assert!(
                fixture
                    .load_test()
                    .unwrap_err()
                    .to_string()
                    .contains(expected_error)
            );
        }
    }

    #[test]
    fn external_reader_validates_selected_bytes_and_windows() {
        let fixture = PreparedFixture::create();
        let mut manifest = fixture.install_external();
        let split = fixture.load_test().unwrap();
        assert_eq!(split.tokenizer_sha256, manifest.tokenizer.artifact.sha256);
        assert_eq!(split.windows.len(), 4);
        assert_eq!(split.windows[0].document_id, "2-test-0000");
        assert_eq!(split.windows[2].document_id, "2-test-0001");
        assert_eq!(split.windows[0].tokens, split.windows[2].tokens);
        assert_eq!(split.windows[1].tokens, [4, 2]);

        let original = fs::read_to_string(fixture.path("test.jsonl")).unwrap();
        let changed = original.replacen("[1,3,4,3,4]", "[1,4,4,3,4]", 1);
        assert_ne!(original, changed);
        fs::write(fixture.path("test.jsonl"), &changed).unwrap();
        assert!(
            fixture
                .load_test()
                .unwrap_err()
                .to_string()
                .contains("checksum mismatch")
        );

        let invalid = original.replacen("[4,2]", "[3,2]", 1);
        fs::write(fixture.path("test.jsonl"), &invalid).unwrap();
        manifest.splits[2].artifact = Artifact::new("test.jsonl", invalid.as_bytes());
        fixture.write_manifest(&serde_json::to_vec(&manifest).unwrap());
        assert!(
            fixture
                .load_test()
                .unwrap_err()
                .to_string()
                .contains("order, overlap or BOS/EOS")
        );
    }

    #[test]
    fn external_reader_checks_all_split_ids_and_requires_bound_byte_bpe() {
        let fixture = PreparedFixture::create();
        let mut manifest = fixture.install_external();
        manifest.splits[0].document_ids.swap(0, 1);
        fixture.write_manifest(&serde_json::to_vec(&manifest).unwrap());
        assert!(
            fixture
                .load_test()
                .unwrap_err()
                .to_string()
                .contains("unique and sorted")
        );

        manifest.splits[0].document_ids.swap(0, 1);
        manifest.source.documents += 1;
        fixture.write_manifest(&serde_json::to_vec(&manifest).unwrap());
        assert!(
            fixture
                .load_test()
                .unwrap_err()
                .to_string()
                .contains("document count mismatch")
        );

        manifest.source.documents -= 1;
        fs::write(fixture.path(TOKENIZER_FILE), TOKENIZER_FIXTURE).unwrap();
        manifest.tokenizer.artifact = Artifact::new(TOKENIZER_FILE, TOKENIZER_FIXTURE);
        fixture.write_manifest(&serde_json::to_vec(&manifest).unwrap());
        assert!(
            fixture
                .load_test()
                .unwrap_err()
                .to_string()
                .contains("requires byte_bpe_sha256")
        );
    }

    #[test]
    fn external_reader_requires_matching_lineage_and_codec_sidecars() {
        let fixture = PreparedFixture::create();
        fixture.install_external();
        for name in [EXTERNAL_SOURCE_LINEAGE, EXTERNAL_BYTE_BPE_CODEC] {
            let path = fixture.path(name);
            let original = fs::read(&path).unwrap();

            fs::write(&path, [&original[..], b"\n"].concat()).unwrap();
            let error = fixture.load_test().unwrap_err().to_string();
            assert!(error.contains("checksum mismatch") && error.contains(name));

            fs::remove_file(&path).unwrap();
            let error = fixture.load_test().unwrap_err().to_string();
            assert!(error.contains("cannot read") && error.contains(name));
            fs::write(path, original).unwrap();
        }
        assert!(fixture.load_test().is_ok());
    }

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
        let mut bridged: serde_json::Value = serde_json::from_slice(TOKENIZER_FIXTURE).unwrap();
        for bad_digest in [
            serde_json::json!("a".repeat(63)),
            serde_json::json!("A".repeat(64)),
            serde_json::Value::Null,
        ] {
            bridged["byte_bpe_sha256"] = bad_digest;
            assert!(Tokenizer::parse(&serde_json::to_vec(&bridged).unwrap()).is_err());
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
