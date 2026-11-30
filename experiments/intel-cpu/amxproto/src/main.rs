#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
mod amx;

fn main() {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    amx::run();

    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    println!("amxproto needs x86_64 Linux: AMX tile permission is requested with arch_prctl.");
}
