use neura_core::{Source, check, parse};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
static NEXT: AtomicU64 = AtomicU64::new(0);
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let p = std::env::temp_dir().canonicalize().unwrap().join(format!(
            "neura-resume-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&p).unwrap();
        Self(p)
    }
    fn run(&self, name: &str, text: String) -> Result<String, String> {
        let source = Source::new(self.0.join(name).to_string_lossy(), text);
        let program = parse(&source).map_err(|d| format!("{d:?}"))?;
        let result = check(&source, &program);
        if !result.diagnostics.is_empty() {
            return Err(format!("{:?}", result.diagnostics));
        }
        neura_runtime::run(&source, &program).map_err(|d| d.render())
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let temporary = std::env::temp_dir().canonicalize().unwrap();
        if self.0.parent() == Some(temporary.as_path())
            && self
                .0
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("neura-resume-"))
        {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}
fn program(steps: usize, load: bool, output: &str) -> String {
    let resume = if load {
        "let restored = load_checkpoint(\"split.nrckpt\", (p, opt, step, epoch, seed, cursor, \"byte-v1/model-v1\", identity))\n    p = restored[0]\n    opt = restored[1]\n    step = restored[2]\n    epoch = restored[3]\n    seed = restored[4]\n    cursor = restored[5]"
    } else {
        "assert(step == 0)"
    };
    format!(
        r#"fn loss[B,T](p: Tensor[f32,257,2], x: Tensor[i64,B,T]) -> Tensor[f32]:
    let e = embedding(p, x)
    return mean(e * e)
fn main() -> unit:
    var p = randn(42,257,2)
    var opt = adamw_init(p)
    var step = 0
    var epoch = 0
    var seed = 19
    var cursor = 0
    let identity = fingerprint("corpus.txt")
    {resume}
    for i in range({steps}):
        let (x,y,next) = token_batch("corpus.txt",2,2,seed,cursor)
        let (value,g) = value_and_grad(loss,p,x)
        let (next_p,next_opt) = adamw(p,g,opt,0.01,0.9,0.999,0.00000001,0.01)
        p = next_p
        opt = next_opt
        step = step + 1
        cursor = next
        if cursor == 6:
            cursor = 0
            epoch = epoch + 1
            seed = seed + 1
    save_checkpoint("{output}", (p,opt,step,epoch,seed,cursor,"byte-v1/model-v1",identity))
    let (x,y,next) = token_batch("corpus.txt",2,2,seed,cursor)
    print(x,y,next,step,epoch,seed)
"#
    )
}
#[test]
fn split_resume_matches_continuous_parameters_optimizer_rng_cursor_and_next_batch() {
    let f = Fixture::new();
    fs::write(f.0.join("corpus.txt"), "abcabcabcabc").unwrap();
    let uninterrupted = f.run("full.nr", program(12, false, "full.nrckpt")).unwrap();
    f.run("first.nr", program(4, false, "split.nrckpt"))
        .unwrap();
    let resumed = f
        .run("resume.nr", program(8, true, "resumed.nrckpt"))
        .unwrap();
    assert_eq!(uninterrupted, resumed);
    assert_eq!(
        fs::read(f.0.join("full.nrckpt")).unwrap(),
        fs::read(f.0.join("resumed.nrckpt")).unwrap()
    );
    fs::write(f.0.join("corpus.txt"), "abcabcabcabd").unwrap();
    let error = f
        .run("changed.nr", program(1, true, "unused.nrckpt"))
        .unwrap_err();
    assert!(error.contains("string identity"), "{error}");
    assert!(!f.0.join("unused.nrckpt").exists());
}
#[test]
fn corrupt_checkpoint_and_failed_save_leave_previous_file_intact() {
    let f = Fixture::new();
    f.run("save.nr","fn main() -> unit:\n    save_checkpoint(\"state.nrckpt\", (tensor([1.0]), 3, \"model-v1\"))\n".into()).unwrap();
    let bytes = fs::read(f.0.join("state.nrckpt")).unwrap();
    let oversized=f.run("oversized.nr","fn main() -> unit:\n    let t = zeros(1048576)\n    save_checkpoint(\"state.nrckpt\", (t,t,t,t,t,t,t,t))\n".into()).unwrap_err();
    assert!(oversized.contains("encoded-size estimate"), "{oversized}");
    assert_eq!(bytes, fs::read(f.0.join("state.nrckpt")).unwrap());
    let error=f.run("bad.nr","fn main() -> unit:\n    save_checkpoint(\"state.nrckpt\", (tensor([1e30]) * tensor([1e30]), 4, \"model-v1\"))\n".into()).unwrap_err();
    assert!(error.contains("non-finite"));
    assert_eq!(bytes, fs::read(f.0.join("state.nrckpt")).unwrap());
    let mut corrupt: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    corrupt["state"][1][1][1] = serde_json::json!(4);
    fs::write(
        f.0.join("state.nrckpt"),
        serde_json::to_vec(&corrupt).unwrap(),
    )
    .unwrap();
    let error=f.run("load.nr","fn main() -> unit:\n    let state = load_checkpoint(\"state.nrckpt\", (zeros(1), 0, \"model-v1\"))\n".into()).unwrap_err();
    assert!(error.contains("checksum"), "{error}");
}
#[test]
fn byte_tokenizer_roundtrips_utf8_and_batches_mask_tail() {
    let f = Fixture::new();
    fs::write(f.0.join("corpus.txt"), "abcde").unwrap();
    let output=f.run("token.nr","fn main() -> unit:\n    let tokens = tokenize(\"Neura: привет 🌍\")\n    assert(decode_tokens(tokens) == \"Neura: привет 🌍\")\n    let (x,y,next) = token_batch(\"corpus.txt\",3,2,0,0)\n    print(x,y,next)\n".into()).unwrap();
    assert!(output.contains("256"));
    assert!(output.contains("-1"));
    assert!(output.trim().ends_with('2'));
}
