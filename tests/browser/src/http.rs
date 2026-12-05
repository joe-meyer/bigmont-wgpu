//! The harness's file server (native only): `pages/` as they are, `kernels/...` generated on request.
//!
//! GET only, one thread per connection, bound by the caller (the `serve` binary binds localhost). A
//! request is answered by [`respond`], which touches no socket, so it can be tested directly.

use crate::kernels;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Component, Path, PathBuf};

/// A response: status line text, content type and body.
#[derive(Debug, PartialEq, Eq)]
pub struct Response {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

impl Response {
    fn text(status: u16, message: &str) -> Response {
        Response {
            status,
            content_type: "text/plain; charset=utf-8",
            body: message.as_bytes().to_vec(),
        }
    }
}

fn content_type(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()) {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript; charset=utf-8",
        Some("wasm") => "application/wasm",
        Some("json") => "application/json",
        Some("wgsl" | "md" | "ts" | "txt") => "text/plain; charset=utf-8",
        _ => "application/octet-stream",
    }
}

/// The file under `root` that `url_path` names, or `None` if it would leave `root` (a `..`, a root
/// or a drive prefix) or names nothing. `/` is `index.html`.
fn file_under(root: &Path, url_path: &str) -> Option<PathBuf> {
    let relative = url_path.trim_start_matches('/');
    let relative = if relative.is_empty() {
        "index.html"
    } else {
        relative
    };
    let mut path = root.to_path_buf();
    for component in Path::new(relative).components() {
        match component {
            Component::Normal(part) => path.push(part),
            _ => return None,
        }
    }
    path.is_file().then_some(path)
}

/// The answer to `GET target` (the request target, query included) for pages in `pages`.
pub fn respond(pages: &Path, target: &str) -> Response {
    let path = target.split(['?', '#']).next().unwrap_or("");
    if let Some(name) = path
        .strip_prefix("/kernels/")
        .and_then(|n| n.strip_suffix(".wgsl"))
    {
        return match kernels::generate(name) {
            Ok(src) => Response {
                status: 200,
                content_type: "text/plain; charset=utf-8",
                body: src.into_bytes(),
            },
            Err(e) => Response::text(404, &e),
        };
    }
    match file_under(pages, path) {
        Some(file) => match std::fs::read(&file) {
            Ok(body) => Response {
                status: 200,
                content_type: content_type(&file),
                body,
            },
            Err(e) => Response::text(500, &format!("cannot read {}: {e}", file.display())),
        },
        None => Response::text(404, "not found"),
    }
}

/// Reads one request from `stream` and answers it.
pub fn serve_connection(mut stream: TcpStream, pages: &Path) -> std::io::Result<()> {
    let mut buf = [0u8; 8192];
    let n = stream.read(&mut buf)?;
    let head = String::from_utf8_lossy(&buf[..n]);
    let mut first = head.lines().next().unwrap_or("").split_whitespace();
    let response = match (first.next(), first.next()) {
        (Some("GET"), Some(target)) => respond(pages, target),
        (Some(_), Some(_)) => Response::text(405, "only GET is served"),
        _ => Response::text(400, "bad request"),
    };
    let reason = match response.status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Internal Server Error",
    };
    write!(
        stream,
        "HTTP/1.1 {} {reason}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        response.status,
        response.content_type,
        response.body.len()
    )?;
    stream.write_all(&response.body)?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    fn pages() -> PathBuf {
        let dir = std::env::temp_dir().join(format!("harness-pages-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("pkg")).unwrap();
        std::fs::write(dir.join("index.html"), "<p>hi</p>").unwrap();
        std::fs::write(dir.join("pkg").join("a.wasm"), [0, 97, 115, 109]).unwrap();
        dir
    }

    #[test]
    fn pages_are_served_with_their_types_and_the_root_is_the_index() {
        let dir = pages();
        let index = respond(&dir, "/");
        assert_eq!(
            (index.status, index.content_type),
            (200, "text/html; charset=utf-8")
        );
        assert_eq!(index.body, b"<p>hi</p>");
        assert_eq!(respond(&dir, "/index.html?k=x#y").body, b"<p>hi</p>");
        let wasm = respond(&dir, "/pkg/a.wasm");
        assert_eq!((wasm.status, wasm.content_type), (200, "application/wasm"));
    }

    #[test]
    fn kernels_are_generated_and_unknown_ones_are_404_with_the_reason() {
        let dir = pages();
        let ok = respond(&dir, "/kernels/matrix/fermat_b64_tpi4_wg64.wgsl");
        assert_eq!(ok.status, 200);
        assert!(String::from_utf8(ok.body).unwrap().contains("@compute"));
        let bad = respond(&dir, "/kernels/matrix/nonsense.wgsl");
        assert_eq!(bad.status, 404);
        assert!(String::from_utf8(bad.body).unwrap().contains("nonsense"));
    }

    #[test]
    fn a_path_cannot_leave_the_pages_folder() {
        let dir = pages();
        for target in [
            "/../Cargo.toml",
            "/pkg/../../Cargo.toml",
            "//etc/passwd",
            "/C:/Windows/win.ini",
            "/missing.html",
        ] {
            assert_eq!(respond(&dir, target).status, 404, "{target}");
        }
    }

    #[test]
    fn a_request_over_a_socket_gets_a_well_formed_answer() {
        let dir = pages();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server_dir = dir.clone();
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            serve_connection(stream, &server_dir).unwrap();
        });
        let mut client = TcpStream::connect(addr).unwrap();
        client
            .write_all(b"GET /index.html HTTP/1.1\r\nHost: x\r\n\r\n")
            .unwrap();
        let mut answer = String::new();
        client.read_to_string(&mut answer).unwrap();
        server.join().unwrap();
        assert!(answer.starts_with("HTTP/1.1 200 OK\r\n"), "{answer}");
        assert!(answer.contains("Content-Length: 9\r\n"));
        assert!(answer.ends_with("<p>hi</p>"));
    }
}
