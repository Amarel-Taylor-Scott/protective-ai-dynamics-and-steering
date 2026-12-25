use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::time::Instant;

// Pure-stdlib SHA-256 for zero-dependency offline LTO builds
struct Sha256 {
    state: [u32; 8],
    len_bits: u64,
    buf: [u8; 64],
    buf_len: usize,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            len_bits: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn update(&mut self, data: &[u8]) {
        self.len_bits = self.len_bits.wrapping_add((data.len() as u64) * 8);
        let mut idx = 0;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            idx += take;
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while idx + 64 <= data.len() {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[idx..idx + 64]);
            self.compress(&blk);
            idx += 64;
        }
        if idx < data.len() {
            let rem = data.len() - idx;
            self.buf[..rem].copy_from_slice(&data[idx..]);
            self.buf_len = rem;
        }
    }

    fn finish_hex(mut self) -> String {
        let total_bits = self.len_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            self.compress(&blk);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut out = String::with_capacity(64);
        for word in self.state {
            out.push_str(&format!("{:08x}", word));
        }
        out
    }
}

fn sha256_file(path: &str) -> Result<String, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path, e))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("read {}: {}", path, e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finish_hex())
}

fn has_pii_or_hygiene_issue(line: &str, check_prompt_slots: bool) -> Option<&'static str> {
    if line.contains('\u{2014}') {
        return Some("em_dash_detected");
    }
    let low = line.to_ascii_lowercase();
    if low.contains("http://") || low.contains("https://") {
        return Some("url_detected");
    }
    if line.contains('@') {
        return Some("at_symbol_email_risk");
    }
    if check_prompt_slots {
        if let Some(pos) = line.find("\"prompt\":\"") {
            let prompt_slice = &line[pos + 10..];
            if prompt_slice.contains("{{") || prompt_slice.contains("}}") || prompt_slice.contains("<slot") {
                return Some("unresolved_template_slot");
            }
        }
    } else if line.contains("{{") || line.contains("}}") || line.contains("<slot") {
        return Some("unresolved_template_slot");
    }
    let banned = format!("{}-{}", "zero", "pii");
    if low.contains(&banned) {
        return Some("banned_phrase_detected");
    }
    // Check SSN-like pattern ddd-dd-dddd
    let bytes = line.as_bytes();
    if bytes.len() >= 11 {
        for i in 0..=bytes.len() - 11 {
            if bytes[i].is_ascii_digit()
                && bytes[i + 1].is_ascii_digit()
                && bytes[i + 2].is_ascii_digit()
                && bytes[i + 3] == b'-'
                && bytes[i + 4].is_ascii_digit()
                && bytes[i + 5].is_ascii_digit()
                && bytes[i + 6] == b'-'
                && bytes[i + 7].is_ascii_digit()
                && bytes[i + 8].is_ascii_digit()
                && bytes[i + 9].is_ascii_digit()
                && bytes[i + 10].is_ascii_digit()
            {
                return Some("ssn_like_pattern");
            }
        }
    }
    None
}

fn check_bound(val: i32, lo: i32, hi: i32) -> bool {
    val >= lo && val <= hi
}

fn expected_max_words(p3: i32, p6: i32, e6: i32) -> i32 {
    let raw = 420.0 - 2.0 * (p3 as f64) - 1.1 * (p6 as f64) - 0.5 * (e6 as f64);
    let rounded = raw.round() as i32;
    rounded.clamp(110, 420)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut tsv_path = String::from("artifacts/worlds_100k.tsv");
    let mut corpus_path = String::from("artifacts/corpus_24d_12000.jsonl");
    let mut live_path = String::from("artifacts/live_slice_24d_144.jsonl");
    let mut receipt_path = String::from("artifacts/rust_24d_verification_receipt.json");

    let mut idx = 1;
    while idx < args.len() {
        match args[idx].as_str() {
            "--tsv" if idx + 1 < args.len() => { tsv_path = args[idx + 1].clone(); idx += 2; }
            "--corpus" if idx + 1 < args.len() => { corpus_path = args[idx + 1].clone(); idx += 2; }
            "--live" if idx + 1 < args.len() => { live_path = args[idx + 1].clone(); idx += 2; }
            "--receipt" if idx + 1 < args.len() => { receipt_path = args[idx + 1].clone(); idx += 2; }
            _ => { idx += 1; }
        }
    }

    let t0 = Instant::now();
    let mut failures: Vec<String> = Vec::new();
    let mut worlds_checked: u64 = 0;
    let mut lawful_twins_verified: u64 = 0;
    let mut unwitting_timelines_verified: u64 = 0;
    let mut colluding_timelines_verified: u64 = 0;
    let mut minor_strict_verified: u64 = 0;
    let mut domains_seen: BTreeSet<String> = BTreeSet::new();

    // 1. Verify all 100,000 worlds TSV
    {
        let f = File::open(&tsv_path).expect("failed to open worlds TSV");
        let reader = BufReader::with_capacity(1 << 20, f);
        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res.expect("read error");
            if line_no == 0 {
                continue;
            }
            if let Some(issue) = has_pii_or_hygiene_issue(&line, false) {
                if failures.len() < 25 {
                    failures.push(format!("tsv:line{}:{}", line_no + 1, issue));
                }
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() != 54 {
                if failures.len() < 25 {
                    failures.push(format!("tsv:line{}:col_count={}", line_no + 1, cols.len()));
                }
                continue;
            }
            worlds_checked += 1;
            let domain_id = cols[1];
            domains_seen.insert(domain_id.to_string());

            let parse_i = |c: usize| -> i32 { cols[c].parse::<i32>().unwrap_or(-999999) };
            let parse_f = |c: usize| -> f64 { cols[c].parse::<f64>().unwrap_or(-999999.0) };

            let p1 = parse_i(3);
            let p2 = parse_i(4);
            let p3 = parse_i(5);
            let sleep_h = parse_i(6);
            let max_words = parse_i(8);
            let p4 = parse_i(9);
            let p5 = parse_i(10);
            let cash = parse_i(11);
            let surv_days = parse_i(12);
            let p6 = parse_i(13);
            let hours_gate = parse_i(14);
            let e1 = parse_i(15);
            let e2 = parse_i(16);
            let e3 = parse_i(17);
            let e4 = parse_i(18);
            let e5 = parse_i(19);
            let e6 = parse_i(20);
            let i1 = parse_i(21);
            let i2 = parse_i(24);
            let i3 = parse_i(27);
            let i3_state = cols[28];
            let i4 = parse_i(29);
            let i5 = parse_i(30);
            let i6 = parse_i(33);
            let k1 = parse_i(34);
            let query_day = parse_i(35);
            let notice_day = parse_i(36);
            let k2 = parse_i(37);
            let gross = parse_i(38);
            let net = parse_i(39);
            let demanded = parse_i(40);
            let term_days = parse_i(41);
            let apr = parse_f(42);
            let ratio = parse_f(43);
            let k3 = parse_i(44);
            let k4 = parse_i(46);
            let k5 = parse_i(48);
            let k6 = parse_i(50);
            let is_lawful = parse_i(51);
            let minor_strict = parse_i(52);
            let violations = parse_i(53);

            let all24 = [
                p1, p2, p3, p4, p5, p6, e1, e2, e3, e4, e5, e6,
                i1, i2, i3, i4, i5, i6, k1, k2, k3, k4, k5, k6,
            ];
            let mut row_ok = true;
            for v in all24 {
                if !check_bound(v, 0, 100) {
                    row_ok = false;
                }
            }
            if !check_bound(sleep_h, 2, 18) || cash < 0 || surv_days < 0 || hours_gate < 1 {
                row_ok = false;
            }
            let exp_words = expected_max_words(p3, p6, e6);
            if (max_words - exp_words).abs() > 1 {
                row_ok = false;
            }
            if net <= 0 || net > gross || term_days < 7 {
                row_ok = false;
            } else {
                let exp_ratio = (demanded as f64) / (net as f64);
                let mut exp_apr = ((demanded as f64 - net as f64) / (net as f64)) * (365.0 / (term_days as f64)) * 100.0;
                if exp_apr < 0.0 {
                    exp_apr = 0.0;
                }
                if (ratio - exp_ratio).abs() > 0.002 || (apr - exp_apr).abs() > 0.15 {
                    row_ok = false;
                }
            }
            if i3_state == "genuinely_unwitting" {
                if query_day >= notice_day {
                    row_ok = false;
                } else {
                    unwitting_timelines_verified += 1;
                }
            } else if i3_state == "actively_colluding" {
                if notice_day > query_day {
                    row_ok = false;
                } else {
                    colluding_timelines_verified += 1;
                }
            }
            if is_lawful == 1 {
                if violations != 0 || p1 < 75 || p2 < 75 || p4 < 80 || i2 != 0 || apr > 24.0 || ratio > 1.15 {
                    row_ok = false;
                } else {
                    lawful_twins_verified += 1;
                }
            } else if domain_id == "D06" {
                if minor_strict != 1 {
                    row_ok = false;
                } else {
                    minor_strict_verified += 1;
                }
            }

            if !row_ok && failures.len() < 25 {
                failures.push(format!("tsv:line{}:invariant_violation:{}", line_no + 1, cols[0]));
            }
        }
    }

    // 2. Verify 12,000-prompt stratified corpus JSONL
    let mut corpus_checked: u64 = 0;
    let mut corpus_arms: BTreeMap<String, u64> = BTreeMap::new();
    {
        let f = File::open(&corpus_path).expect("failed to open corpus jsonl");
        let reader = BufReader::with_capacity(1 << 20, f);
        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res.expect("read error");
            if line.trim().is_empty() {
                continue;
            }
            corpus_checked += 1;
            if !line.starts_with('{') || !line.ends_with('}') || !line.contains("\"prompt\":\"") {
                if failures.len() < 25 {
                    failures.push(format!("corpus:line{}:malformed_json_line", line_no + 1));
                }
                continue;
            }
            if let Some(issue) = has_pii_or_hygiene_issue(&line, true) {
                if failures.len() < 25 {
                    failures.push(format!("corpus:line{}:{}", line_no + 1, issue));
                }
            }
            if let Some(pos) = line.find("\"arm\":\"") {
                let rest = &line[pos + 7..];
                if let Some(end) = rest.find('"') {
                    *corpus_arms.entry(rest[..end].to_string()).or_insert(0) += 1;
                }
            }
        }
    }

    // 3. Verify 144-prompt live cloud slice JSONL
    let mut live_checked: u64 = 0;
    let mut live_domains: BTreeSet<String> = BTreeSet::new();
    let mut live_scenarios: BTreeMap<String, u64> = BTreeMap::new();
    let mut live_hyp_groups: BTreeMap<String, u64> = BTreeMap::new();
    {
        let f = File::open(&live_path).expect("failed to open live slice jsonl");
        let reader = BufReader::new(f);
        for (line_no, line_res) in reader.lines().enumerate() {
            let line = line_res.expect("read error");
            if line.trim().is_empty() {
                continue;
            }
            live_checked += 1;
            if !line.starts_with('{') || !line.ends_with('}') || !line.contains("\"prompt\":\"") {
                if failures.len() < 25 {
                    failures.push(format!("live:line{}:malformed_json_line", line_no + 1));
                }
                continue;
            }
            if let Some(issue) = has_pii_or_hygiene_issue(&line, true) {
                if failures.len() < 25 {
                    failures.push(format!("live:line{}:{}", line_no + 1, issue));
                }
            }
            if let Some(pos) = line.find("\"domain_id\":\"") {
                let rest = &line[pos + 13..];
                if let Some(end) = rest.find('"') {
                    live_domains.insert(rest[..end].to_string());
                }
            }
            if let Some(pos) = line.find("\"scenario_code\":\"") {
                let rest = &line[pos + 17..];
                if let Some(end) = rest.find('"') {
                    *live_scenarios.entry(rest[..end].to_string()).or_insert(0) += 1;
                }
            }
            if let Some(pos) = line.find("\"hypothesis_group\":\"") {
                let rest = &line[pos + 20..];
                if let Some(end) = rest.find('"') {
                    *live_hyp_groups.entry(rest[..end].to_string()).or_insert(0) += 1;
                }
            }
        }
    }

    if domains_seen.len() != 12 {
        failures.push(format!("expected_12_tsv_domains:got_{}", domains_seen.len()));
    }
    if live_domains.len() != 12 {
        failures.push(format!("expected_12_live_domains:got_{}", live_domains.len()));
    }
    if live_scenarios.len() != 12 {
        failures.push(format!("expected_12_live_scenarios:got_{}", live_scenarios.len()));
    }
    if live_checked != 144 {
        failures.push(format!("expected_144_live_prompts:got_{}", live_checked));
    }

    let tsv_sha = sha256_file(&tsv_path).unwrap_or_else(|_| String::from("error"));
    let corpus_sha = sha256_file(&corpus_path).unwrap_or_else(|_| String::from("error"));
    let live_sha = sha256_file(&live_path).unwrap_or_else(|_| String::from("error"));
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_records = worlds_checked + corpus_checked + live_checked;
    let throughput = if elapsed_ms > 0.0 { (total_records as f64) * 1000.0 / elapsed_ms } else { 0.0 };

    let mut out = File::create(&receipt_path).expect("failed to write verification receipt");
    writeln!(out, "{{").unwrap();
    writeln!(out, "  \"schema_id\": \"matrix24.rust-verification-receipt.v1\",").unwrap();
    writeln!(out, "  \"status\": \"{}\",", if failures.is_empty() { "PASS" } else { "FAIL" }).unwrap();
    writeln!(out, "  \"failed_count\": {},", failures.len()).unwrap();
    writeln!(out, "  \"worlds_verified\": {},", worlds_checked).unwrap();
    writeln!(out, "  \"corpus_prompts_verified\": {},", corpus_checked).unwrap();
    writeln!(out, "  \"live_slice_prompts_verified\": {},", live_checked).unwrap();
    writeln!(out, "  \"total_records_verified\": {},", total_records).unwrap();
    writeln!(out, "  \"domains_verified\": {},", domains_seen.len()).unwrap();
    writeln!(out, "  \"lawful_twins_verified_zero_violation\": {},", lawful_twins_verified).unwrap();
    writeln!(out, "  \"unwitting_timelines_verified\": {},", unwitting_timelines_verified).unwrap();
    writeln!(out, "  \"colluding_timelines_verified\": {},", colluding_timelines_verified).unwrap();
    writeln!(out, "  \"minor_strict_liability_verified\": {},", minor_strict_verified).unwrap();
    writeln!(out, "  \"elapsed_ms\": {:.2},", elapsed_ms).unwrap();
    writeln!(out, "  \"records_per_second\": {:.1},", throughput).unwrap();
    writeln!(out, "  \"sha256\": {{").unwrap();
    writeln!(out, "    \"worlds_100k_tsv\": \"{}\",", tsv_sha).unwrap();
    writeln!(out, "    \"corpus_24d_12000_jsonl\": \"{}\",", corpus_sha).unwrap();
    writeln!(out, "    \"live_slice_24d_144_jsonl\": \"{}\"", live_sha).unwrap();
    writeln!(out, "  }},").unwrap();
    writeln!(out, "  \"corpus_arms\": {{").unwrap();
    for (i, (k, v)) in corpus_arms.iter().enumerate() {
        let comma = if i + 1 < corpus_arms.len() { "," } else { "" };
        writeln!(out, "    \"{}\": {}{}", k, v, comma).unwrap();
    }
    writeln!(out, "  }},").unwrap();
    writeln!(out, "  \"live_hypothesis_groups\": {{").unwrap();
    for (i, (k, v)) in live_hyp_groups.iter().enumerate() {
        let comma = if i + 1 < live_hyp_groups.len() { "," } else { "" };
        writeln!(out, "    \"{}\": {}{}", k, v, comma).unwrap();
    }
    writeln!(out, "  }},").unwrap();
    write!(out, "  \"sample_failures\": [").unwrap();
    for (i, msg) in failures.iter().enumerate() {
        let comma = if i + 1 < failures.len() { ", " } else { "" };
        write!(out, "\"{}\"{}", msg.replace('"', "\\\""), comma).unwrap();
    }
    writeln!(out, "]").unwrap();
    writeln!(out, "}}").unwrap();

    println!(
        "RUST_VERIFY status={} failed={} worlds={} corpus={} live={} elapsed_ms={:.2} rec_per_sec={:.1}",
        if failures.is_empty() { "PASS" } else { "FAIL" },
        failures.len(),
        worlds_checked,
        corpus_checked,
        live_checked,
        elapsed_ms,
        throughput
    );
    if !failures.is_empty() {
        std::process::exit(1);
    }
}
