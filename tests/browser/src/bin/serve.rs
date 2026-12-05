//! Serves the browser pages on localhost, generating the kernels they ask for.
//!
//!   cargo run --release -p megamath-wasm --bin serve -- [--port N] [--pages DIR]
//!
//! The default port is 8765 and the default folder is `pages/` of this crate. Open
//! `http://localhost:PORT/rust.html` and the other pages as `README.md` describes. Only localhost can
//! connect.

#[cfg(not(target_arch = "wasm32"))]
fn main() -> std::process::ExitCode {
    use std::net::TcpListener;
    use std::path::PathBuf;

    let mut port = 8765u16;
    let mut pages = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("pages");
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let value = args.next();
        match (flag.as_str(), value) {
            ("--port", Some(v)) => match v.parse() {
                Ok(p) => port = p,
                Err(e) => return fail(&format!("--port: {e}")),
            },
            ("--pages", Some(v)) => pages = PathBuf::from(v),
            (other, _) => return fail(&format!("unknown or incomplete flag {other}")),
        }
    }
    if !pages.is_dir() {
        return fail(&format!("{} is not a folder", pages.display()));
    }
    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(e) => return fail(&format!("cannot listen on 127.0.0.1:{port}: {e}")),
    };
    eprintln!("serving {} on http://localhost:{port}/", pages.display());
    for stream in listener.incoming().flatten() {
        let pages = pages.clone();
        std::thread::spawn(move || {
            if let Err(e) = megamath_wasm::http::serve_connection(stream, &pages) {
                eprintln!("connection: {e}");
            }
        });
    }
    std::process::ExitCode::SUCCESS
}

#[cfg(not(target_arch = "wasm32"))]
fn fail(message: &str) -> std::process::ExitCode {
    eprintln!("serve: {message}");
    std::process::ExitCode::from(2)
}

#[cfg(target_arch = "wasm32")]
fn main() {}
