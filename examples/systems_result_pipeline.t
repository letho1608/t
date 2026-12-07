# examples/systems_result_pipeline.t — Safe systems pipeline with Result<T, E>, Option<T>, ? and except-as
import result

fn parse_positive_int(raw: str):
    let s = raw.strip()
    if s.len == 0:
        return result.Err("empty input")
    try:
        let v = int(s)
        if v <= 0:
            return result.Err("non-positive value: " + s)
        return result.Ok(v)
    except as e:
        return result.Err("invalid integer '" + s + "': " + str(e))

fn parse_record(line: str):
    let parts = line.split(":")
    if parts.len != 2:
        return result.Err("malformed record: " + line)
    name, qty_raw = parts
    let qty = parse_positive_int(qty_raw)?
    return result.Ok({"item": name.strip(), "qty": qty})

fn find_item(records, target: str):
    for rec in records:
        if rec["item"] == target:
            return result.Some(rec["qty"])
    return result.None()

fn main():
    let raw_lines = [
        "gpu-node: 16",
        "cpu-node: 64",
        "bad-line-without-colon",
        "ssd-rack: -4",
        "nvme-pool: 128"
    ]

    mut valid = []
    mut errors = []
    for line in raw_lines:
        let res = parse_record(line)
        if res.is_ok():
            valid.append(res.unwrap())
        else:
            errors.append(res.err())

    print(f"Parsed {valid.len} valid records, {errors.len} rejected:")
    for r in valid:
        print(f"  [OK]  {r['item']:<12} qty={r['qty']}")
    for err_msg in errors:
        print(f"  [ERR] {err_msg}")

    let found = find_item(valid, "nvme-pool")
    let missing = find_item(valid, "tape-drive")
    print(f"Lookup 'nvme-pool'  -> {found} (unwrap_or={found.unwrap_or(0)})")
    print(f"Lookup 'tape-drive' -> {missing} (unwrap_or={missing.unwrap_or(0)})")

main()
