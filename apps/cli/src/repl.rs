//! `koto repl`: a line-oriented driver for the real IME session state machine.

use std::io::{BufRead, Write};

use anyhow::Result;
use koto_core::{Key, Session};

use crate::EngineArgs;

const HELP: &str = "\
Type keys and press Enter to see candidates (they are fed to a real IME session).
  <digits 1-9>   pick a candidate on the page        (empty line) commit highlighted (Space)
  :enter         commit raw keys                      :bs [n]      backspace n times
  :esc           cancel composition                   :shift       Shift tap (中/En)
  :next / :prev  page                                 :app <id>    set host bundle id
  :help          this help                            :quit        exit
Punctuation typed alone (e.g. `,`) goes through the punctuation mapper.";

/// Runs the REPL.
pub fn run(args: EngineArgs) -> Result<()> {
    let engine = args.engine()?;
    let mut session = Session::new(engine.clone());
    session.set_bundle_id(args.bundle_id.as_deref());
    println!(
        "koto repl — scheme {}, profile {}, reranker {} (:help for help)",
        engine.config().decoder.scheme.name(),
        if engine.profile().is_some() {
            "on"
        } else {
            "off"
        },
        engine.reranker_name()
    );
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    loop {
        print!("[{}] > ", session.mode().label());
        out.flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let line = line.trim_end_matches(['\n', '\r']);
        let mut parts = line.split_whitespace();
        match parts.next() {
            None => {
                session.handle_key(Key::Space);
            }
            Some(":quit") | Some(":q") => break,
            Some(":help") => println!("{HELP}"),
            Some(":enter") => {
                session.handle_key(Key::Enter);
            }
            Some(":esc") => {
                session.handle_key(Key::Escape);
            }
            Some(":shift") => {
                session.handle_key(Key::ShiftTap);
            }
            Some(":next") => {
                session.handle_key(Key::PageDown);
            }
            Some(":prev") => {
                session.handle_key(Key::PageUp);
            }
            Some(":bs") => {
                let n = parts.next().and_then(|n| n.parse().ok()).unwrap_or(1);
                for _ in 0..n {
                    if !session.handle_key(Key::Backspace) {
                        println!("  (backspace passed to host)");
                    }
                }
            }
            Some(":app") => {
                session.set_bundle_id(parts.next());
                println!("  bundle id = {:?}", session.bundle_id());
            }
            Some(_) => {
                for c in line.chars() {
                    let key = if c == ' ' { Key::Space } else { Key::Char(c) };
                    if !session.handle_key(key) {
                        println!("  ({c:?} passed to host)");
                    }
                }
            }
        }
        let commit = session.take_commit();
        if !commit.is_empty() {
            println!("  ⏎ commit: {commit}");
        }
        let v = session.view();
        if !v.preedit.is_empty() {
            println!("  preedit: {}", v.preedit);
            let cands: Vec<String> = v
                .candidates
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if i == v.highlighted {
                        format!("[{}.{c}]", i + 1)
                    } else {
                        format!("{}.{c}", i + 1)
                    }
                })
                .collect();
            println!(
                "  {}{}{}",
                if v.has_prev { "‹ " } else { "" },
                cands.join("  "),
                if v.has_next { " ›" } else { "" }
            );
        }
    }
    Ok(())
}
