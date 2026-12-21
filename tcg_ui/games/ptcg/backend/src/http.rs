//! Loopback-only single-table service: one request at a time, no network lobby.

use std::{fs, io::Cursor, path::Path};

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::json;
use tiny_http::{Header, Method, Request, Response, Server};

use crate::game::{Answer, App, Start};

type Reply = Response<Cursor<Vec<u8>>>;
const MAX_BODY: usize = 64 * 1024;

fn send(code: u16, mime: &str, data: Vec<u8>) -> Reply {
    let mut reply = Response::from_data(data).with_status_code(code);
    for (name, value) in [
        ("Content-Type", mime),
        ("Cache-Control", "no-store"),
        ("X-Content-Type-Options", "nosniff"),
        ("Cross-Origin-Resource-Policy", "same-origin"),
        (
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'",
        ),
    ] {
        reply.add_header(Header::from_bytes(name, value).unwrap());
    }
    reply
}

fn json_response(code: u16, value: &impl Serialize) -> Reply {
    send(
        code,
        "application/json; charset=utf-8",
        serde_json::to_vec(value).unwrap(),
    )
}

fn error(code: u16, message: &str) -> Reply {
    json_response(code, &json!({"error":message}))
}

fn asset(path: &str) -> Option<(&str, &'static str)> {
    if path == "/" || path == "/index.html" {
        return Some(("index.html", "text/html; charset=utf-8"));
    }
    let name = path.strip_prefix("/assets/")?;
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
    {
        return None;
    }
    let mime = if name.ends_with(".js") {
        "text/javascript; charset=utf-8"
    } else if name.ends_with(".css") {
        "text/css; charset=utf-8"
    } else {
        return None;
    };
    Some((&path[1..], mime))
}

fn header<'a>(request: &'a Request, name: &'static str) -> Option<&'a str> {
    request
        .headers()
        .iter()
        .find(|h| h.field.equiv(name))
        .map(|h| h.value.as_str())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Viewer {
    seat: u8,
    revision: u64,
}

#[derive(Deserialize)]
struct Submit<T> {
    seat: u8,
    revision: u64,
    request_id: String,
    #[serde(flatten)]
    data: T,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Selection {
    indices: Vec<u16>,
}

fn handoff(app: &App<'_>) -> Reply {
    // A switch must never prefetch the incoming seat's private cards.
    json_response(
        200,
        &json!({"revision":app.revision,"seat":app.state["seat"]}),
    )
}

fn authorize(app: &App<'_>, seat: u8, revision: u64) -> Option<Reply> {
    if revision != app.revision {
        return Some(error(409, "操作已失效，请同步对局"));
    }
    if app.state["seat"] != seat {
        return Some(error(403, "不是当前操作席位，请同步对局"));
    }
    None
}

fn mutate<T: DeserializeOwned>(
    bytes: &[u8],
    app: &mut App<'_>,
    commit: impl FnOnce(&mut App<'_>, T, u64) -> Result<(), String>,
) -> Reply {
    let Ok(cmd) = serde_json::from_slice::<Submit<T>>(bytes) else {
        return error(400, "请求必须包含当前版本、席位、操作编号和有效参数");
    };
    if let Some(denied) = authorize(app, cmd.seat, cmd.revision) {
        return denied;
    }
    if cmd.request_id.is_empty() || cmd.request_id.len() > 100 {
        return error(400, "操作编号无效");
    }
    if app.accepted.contains(&cmd.request_id) {
        return error(409, "重复的请求，请同步对局");
    }
    match commit(app, cmd.data, cmd.revision) {
        Ok(()) => {
            app.accepted.insert(cmd.request_id);
            handoff(app)
        }
        Err(_) => error(422, "操作无效，请检查牌组、席位或选项后重试"),
    }
}

fn valid_origin(host: &str, origin: Option<&str>, port: u16) -> bool {
    (host == format!("127.0.0.1:{port}") || host == format!("localhost:{port}"))
        && origin.is_none_or(|value| value.strip_prefix("http://") == Some(host))
}

fn handle(request: &mut Request, app: &mut App<'_>, dist: &Path, port: u16) -> Reply {
    let host = header(request, "Host").unwrap_or_default();
    if !valid_origin(host, header(request, "Origin"), port) {
        return error(403, "仅支持本机同源访问");
    }
    let path = request
        .url()
        .split('?')
        .next()
        .unwrap_or_default()
        .to_owned();
    match (request.method(), path.as_str()) {
        (Method::Get, "/api/state") => handoff(app),
        (Method::Get, "/api/drafts") => match crate::drafts::imports(&app.catalog) {
            Ok(decks) => json_response(200, &decks),
            Err(msg) => error(422, &msg),
        },
        (Method::Get, "/api/cards") => json_response(200, &app.catalog.cards),
        (Method::Get, "/api/pending") => json_response(200, &app.catalog.pending),
        (Method::Get, "/api/default-decks") => json_response(200, &app.catalog.decks),
        (Method::Post, "/api/new" | "/api/answer" | "/api/reveal") => {
            if !header(request, "Content-Type")
                .is_some_and(|v| v.split(';').next() == Some("application/json"))
            {
                return error(415, "请提交 JSON 请求");
            }
            let Some(length) = request.body_length().filter(|&n| n <= MAX_BODY) else {
                return error(413, "请求超出大小限制");
            };
            let mut bytes = vec![0; length];
            if request.as_reader().read_exact(&mut bytes).is_err() {
                return error(400, "请求不完整");
            }
            match path.as_str() {
                "/api/reveal" => {
                    let Ok(viewer) = serde_json::from_slice::<Viewer>(&bytes) else {
                        return error(400, "请提供当前版本和席位");
                    };
                    authorize(app, viewer.seat, viewer.revision)
                        .unwrap_or_else(|| json_response(200, &app.state))
                }
                "/api/new" => mutate::<Start>(&bytes, app, |app, start, _| app.start(start)),
                _ => mutate::<Selection>(&bytes, app, |app, selection, revision| {
                    app.answer(Answer {
                        revision,
                        indices: selection.indices,
                    })
                }),
            }
        }
        (Method::Get, path) if let Some((file, mime)) = asset(path) => {
            match fs::read(dist.join(file)) {
                Ok(content) => send(200, mime, content),
                Err(_) => error(404, "请先构建 PTCG 前端"),
            }
        }
        _ => error(404, "没有此资源"),
    }
}

pub fn serve(
    app: &mut App<'_>,
    dist: &Path,
    port: u16,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let server = Server::http(("127.0.0.1", port))?;
    let port = server.server_addr().to_ip().ok_or("未找到本机端口")?.port();
    println!(
        "PTCG · http://127.0.0.1:{port}/ · 可用卡牌 {} 张",
        app.catalog.cards.len()
    );
    for mut request in server.incoming_requests() {
        let reply = handle(&mut request, app, dist, port);
        if let Err(error) = request.respond(reply) {
            eprintln!("无法写入响应 {error}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires TCG_DATA_DIR with a PTCG CN release"]
    fn local_api_accepts_a_fresh_answer_only_once() {
        use tcg_ptcg::ReproductionPool;
        use tiny_http::TestRequest;
        let assets = crate::assets::Assets::load().unwrap();
        let pack = tcg_pack::read_pack(&assets.pack).unwrap();
        let pool = ReproductionPool::standard(&pack).unwrap();
        assert!(crate::projection::Catalog::load(&assets.ui, b"wrong", &pool).is_err());
        let catalog = crate::projection::Catalog::load(&assets.ui, &assets.pack, &pool).unwrap();
        let mut app = App::new(&pack, pool, catalog).unwrap();
        let seat = app.state["seat"].as_u64().unwrap();
        let rev = app.revision;
        let post = |app: &mut App<'_>, path: &'static str, payload: serde_json::Value| {
            let req = TestRequest::new()
                .with_method(Method::Post)
                .with_header(Header::from_bytes("Host", "127.0.0.1:8783").unwrap())
                .with_header(Header::from_bytes("Content-Type", "application/json").unwrap())
                .with_path(path)
                // tiny_http TestRequest requires static input for this fixed set of fixtures.
                .with_body(payload.to_string().leak());
            handle(&mut req.into(), app, Path::new("."), 8783)
                .status_code()
                .0
        };
        assert_eq!(
            post(
                &mut app,
                "/api/reveal",
                json!({"revision":rev,"seat":1-seat})
            ),
            403
        );
        assert_eq!(
            post(&mut app, "/api/reveal", json!({"revision":rev,"seat":seat})),
            200
        );
        assert_eq!(post(&mut app, "/api/answer", json!({"indices":[0]})), 400);
        assert_eq!(
            post(
                &mut app,
                "/api/new",
                json!({"revision":rev,"seat":seat,"request_id":"n","decks":[[],[]]})
            ),
            422
        );
        assert_eq!(
            post(
                &mut app,
                "/api/answer",
                json!({"revision":rev,"seat":seat,"request_id":"a","indices":[-1]})
            ),
            400
        );
        let payload = json!({"revision":rev,"seat":seat,"request_id":"a","indices":[0]});
        assert_eq!(post(&mut app, "/api/answer", payload.clone()), 200);
        assert_eq!(post(&mut app, "/api/answer", payload), 409);
        let seat = app.state["seat"].as_u64().unwrap();
        assert_eq!(
            post(
                &mut app,
                "/api/new",
                json!({"revision":rev+1,"seat":seat,"request_id":"a"})
            ),
            409
        );
        assert_eq!(
            post(
                &mut app,
                "/api/new",
                json!({"revision":rev+1,"seat":seat,"request_id":"b"})
            ),
            200
        );
        assert_eq!(app.revision, rev + 2);
    }

    #[test]
    fn serving_paths_cannot_escape_dist() {
        assert!(asset("/assets/index-3abc_test.js").is_some());
        for path in [
            "/../Cargo.toml",
            "/assets/../a.js",
            "/assets/%2fabc.js",
            "/assets/a.js.map",
            "/assets/C:\\foo.js",
        ] {
            assert!(asset(path).is_none(), "{path}");
        }
    }

    #[test]
    fn host_and_origin_are_bound_to_loopback() {
        let host = "127.0.0.1:8783";
        assert!(valid_origin(host, None, 8783));
        assert!(valid_origin(host, Some("http://127.0.0.1:8783"), 8783));
        assert!(!valid_origin(host, None, 8784));
        assert!(!valid_origin("another.example", None, 8783));
        assert!(!valid_origin(host, Some("https://another.example"), 8783));
        assert!(!valid_origin(host, Some("null"), 8783));
    }
}
