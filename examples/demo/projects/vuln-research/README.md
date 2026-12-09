# vuln-research

My vulnerability research workspace: fuzzing harnesses for open source C parser libraries, crash
triage scripts, and notes on bug classes and disclosure.

- `targets/`: the C libraries under test, one folder each (a TLV record library, a chunked image
  decoder), built with ASan and libFuzzer instrumentation.
- `harnesses/`: cargo-fuzz harnesses in Rust that call each library through FFI. Each harness
  drives one fixed sequence of API calls.
- `scripts/triage_crashes.py`: deduplicates crashes by stack hash and minimises inputs.
- `notes/bug-classes.md`: one entry per bug class seen in the targets.
- `notes/disclosure.md`: how I report bugs to vendors and when I publish.
