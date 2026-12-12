//! Smoke tests for the `primordia` binary.

use std::process::{Command, Output};

fn primordia(args: &[&str]) -> Output {
    // Run in a scratch dir so nothing can touch the developer's saves/.
    let dir = std::env::temp_dir().join(format!("primordia-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    Command::new(env!("CARGO_BIN_EXE_primordia"))
        .args(args)
        .current_dir(&dir)
        .output()
        .expect("failed to spawn primordia")
}

#[test]
fn headless_json_report() {
    let out = primordia(&[
        "--headless",
        "--seed",
        "7",
        "--ticks",
        "5",
        "--size",
        "32x16",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 1, "{stdout}");
    let v: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
    assert_eq!(v["seed"], 7);
    assert_eq!(v["tick"], 5);
    assert_eq!(v["width"], 32);
    assert_eq!(v["height"], 16);
    let channels = v["channels"].as_u64().unwrap() as usize;
    assert_eq!(v["channel_masses"].as_array().unwrap().len(), channels);
    for key in ["mass", "motion", "entropy", "score", "ticks_per_second"] {
        assert!(v[key].is_number(), "{key} missing: {v}");
    }
}

#[test]
fn headless_is_reproducible_across_processes() {
    let args = [
        "--headless",
        "--seed=0x2a",
        "-t",
        "8",
        "--size=32x16",
        "--json",
    ];
    let strip = |o: Output| {
        let mut v: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
        v.as_object_mut().unwrap().remove("ticks_per_second");
        v
    };
    assert_eq!(strip(primordia(&args)), strip(primordia(&args)));
}

#[test]
fn headless_human_report() {
    let out = primordia(&["--headless", "-s", "1", "-t", "2", "--size", "24x12"]);
    assert!(out.status.success());
    let s = String::from_utf8(out.stdout).unwrap();
    assert!(s.starts_with("seed=0x1 tick=2 field=24x12"), "{s}");
}

#[test]
fn help_prints_usage() {
    for flag in ["--help", "-h"] {
        let out = primordia(&[flag]);
        assert!(out.status.success());
        let s = String::from_utf8(out.stdout).unwrap();
        assert!(s.contains("USAGE:") && s.contains("--headless"), "{s}");
    }
}

#[test]
fn version_matches_cargo() {
    let out = primordia(&["--version"]);
    assert!(out.status.success());
    assert_eq!(
        String::from_utf8(out.stdout).unwrap().trim(),
        format!("primordia {}", env!("CARGO_PKG_VERSION"))
    );
}

#[test]
fn bad_args_exit_with_code_2() {
    for args in [
        &["--wat"][..],
        &["--seed", "banana"],
        &["--size", "10x10"],
        &["--ticks"],
    ] {
        let out = primordia(args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert!(out.stdout.is_empty(), "{args:?} wrote to stdout");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("error:"),
            "{args:?}"
        );
    }
}

#[test]
fn headless_census_is_opt_in_and_budgeted() {
    let out = primordia(&["--headless", "--census", "--json", "-s", "7", "-t", "0"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let sample: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(sample["census"]["status"], "observed");
    assert!(sample["census"]["observation"]["previous_tick"].is_null());
    assert!(
        sample["census"]["observation"]["candidates"]
            .as_u64()
            .unwrap()
            > 0
    );
    for args in [
        &["--census"][..],
        &["--headless", "--census", "--size", "264x144", "-t", "0"],
    ] {
        let out = primordia(args);
        assert_eq!(out.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&out.stderr).contains("--census"));
    }
}

#[test]
fn checkpoint_cli_resumes_with_identical_reports_and_refuses_to_clobber() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let directory = std::env::temp_dir().join(format!(
        "primordia-archive-cli-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&directory).unwrap();
    let path = directory.join("world.json");
    let path_arg = path.to_str().unwrap();
    let first = primordia(&[
        "--headless",
        "--seed",
        "7",
        "--size",
        "48x32",
        "--ticks",
        "12",
        "--checkpoint-out",
        path_arg,
    ]);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let original = std::fs::read(&path).unwrap();

    let canonical = |run: Output| {
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let mut report: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
        report.as_object_mut().unwrap().remove("ticks_per_second");
        report
    };
    let resumed = primordia(&[
        "--headless",
        "--checkpoint-in",
        path_arg,
        "--ticks",
        "9",
        "--json",
    ]);
    let control = primordia(&[
        "--headless",
        "--seed",
        "7",
        "--size",
        "48x32",
        "--ticks",
        "21",
        "--json",
    ]);
    assert_eq!(canonical(resumed), canonical(control));
    let collision = primordia(&[
        "--headless",
        "--checkpoint-in",
        path_arg,
        "--checkpoint-out",
        path_arg,
        "--ticks",
        "1",
    ]);
    assert!(!collision.status.success());
    assert_eq!(std::fs::read(&path).unwrap(), original);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(directory).unwrap();
}

#[test]
fn tidal_cli_runs_the_matched_control_and_rejects_mixed_modes() {
    let run = |mode| {
        let out = primordia(&[
            "--headless",
            mode,
            "--seed",
            "7",
            "--size",
            "37x24",
            "--ticks",
            "30",
            "--every",
            "10",
            "--json",
        ]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
            .collect::<Vec<_>>()
    };
    let tide = run("--tidal");
    let control = run("--tidal-control");
    assert_eq!(tide.len(), 3);
    assert_eq!(tide, run("--tidal"));
    for (i, (a, b)) in tide.iter().zip(&control).enumerate() {
        assert_eq!(a["tick"], 10 * (i + 1));
        assert_eq!(a["mass_initial"], b["mass_initial"]);
        assert!(a["mass_residual"].as_f64().unwrap().abs() < 1e-10);
        assert!(b["mass_residual"].as_f64().unwrap().abs() < 1e-10);
        assert_ne!(a["density_variance"], b["density_variance"]);
    }
    for args in [
        &["--tidal"][..],
        &["--headless", "--tidal", "--tidal-control"],
        &["--headless", "--tidal", "--gpu"],
        &["--headless", "--tidal", "--checkpoint-out", "invalid.json"],
        &["--headless", "--tidal", "--census"],
        &[
            "--headless",
            "--tidal",
            "--size",
            "512x288",
            "--ticks",
            "50000",
        ],
    ] {
        assert_eq!(primordia(args).status.code(), Some(2), "{args:?}");
    }
}

#[test]
fn manyfold_cli_emits_ordered_pairs_on_an_explicit_budget() {
    let out = primordia(&[
        "--headless",
        "--survey",
        "3",
        "--workers",
        "2",
        "--seed",
        "42",
        "--size",
        "24x12",
        "--ticks",
        "8",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let r: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(r["schema"], "primordia-manyfold-v1");
    assert_eq!(r["effective_workers"], 2);
    assert_eq!(r["total_cell_steps"], 3 * 2 * 24 * 12 * 8);
    assert_eq!(r["results"][0]["seed"], 42);
    assert_eq!(r["results"][2]["seed"], 44);
    assert_eq!(
        r["results"][0]["tidal"]["mass_initial"],
        r["results"][0]["control"]["mass_initial"]
    );
    for args in [
        &["--headless", "--workers", "2"][..],
        &["--survey", "3"],
        &["--headless", "--survey", "3", "--tidal"],
        &["--headless", "--survey", "3", "--ticks", "0"],
        &[
            "--headless",
            "--survey",
            "24",
            "--size",
            "512x288",
            "--ticks",
            "50000",
        ],
    ] {
        assert_eq!(primordia(args).status.code(), Some(2), "{args:?}");
    }
}
