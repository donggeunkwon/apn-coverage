from collections import deque


def check_stream(raw_ids, raw_luts, proof_rows, true_classes, weights, cap,
                 expected_y, endpoint_rows):
    budgets = (1024, 2048, 3744)
    gates = ("off", "quiet64")
    if len(raw_ids) != max(budgets) or len(expected_y) != len(raw_ids):
        raise ValueError("Incomplete campaign")
    targets = {(r["gate"], int(r["budget"])): r for r in endpoint_rows}
    if len(endpoint_rows) != 6 or set(targets) != {(g, h) for g in gates for h in budgets}:
        raise ValueError("Expected both gates at all three budgets")

    raw_seen, linked, timed_out, outside = set(), set(), set(), set()
    oracle_seen = set()
    missing = sum(map(int, weights))
    history = deque(maxlen=64)
    active_counts = {g: 0 for g in gates}
    positive_counts = {g: 0 for g in gates}
    first_cross = {}
    validated = 0

    for t, index in enumerate(raw_ids, 1):
        key = bytes(raw_luts[index])
        prior_u_count = len(timed_out)
        if key in raw_seen:
            y = 0
        else:
            raw_seen.add(key)
            record = proof_rows[index]
            if int(record["blind_index"]) != index or int(record["cap"]) != cap:
                raise ValueError("Wrong proof ledger row")
            status = record["status"]
            target = int(record["ref_index"])
            attempts, shortlist = int(record["attempts"]), int(record["shortlist_mask"])
            if status == "W":
                if not (0 <= target < 24 and 0 < attempts <= cap and shortlist & (1 << target)):
                    raise ValueError("Invalid anchor assignment")
                y = int(target not in linked)
                linked.add(target)
            elif status == "U":
                if target != -1 or attempts != cap or not shortlist:
                    raise ValueError("Timeout requires an exhausted search with a viable target")
                y = 1
                timed_out.add(key)
            elif status == "N":
                if target != -1 or attempts != 0 or shortlist:
                    raise ValueError("Outside record disagrees with shortlist")
                y = 1
                outside.add(key)
            else:
                raise ValueError(f"Unexpected proof status {status}")

        cls = int(true_classes[index])
        fresh = cls not in oracle_seen
        if fresh:
            missing -= int(weights[cls])
            oracle_seen.add(cls)
        if y != int(expected_y[t - 1]) or y < int(fresh):
            raise ValueError(f"Invalid novelty score at draw {t}")
        for gate in gates:
            if gate not in first_cross:
                active = t > 32 and (gate == "off" or (len(history) == 64 and not any(history)))
                if active:
                    active_counts[gate] += 1
                    positive_counts[gate] += y
                crosses = False
                if t > 32 and t % 16 == 0:
                    positive = positive_counts[gate]
                    negative = active_counts[gate] - positive
                    wealth = sum(((1 - a) / .99) ** negative * (a / .01) ** positive
                                 for a in (0., .0025, .005)) / 3
                    crosses = wealth >= 200
                if crosses or t in budgets:
                    snapshot = dict(draws=t, declared=int(crosses), missing_rows=missing,
                                    pending_u=len(timed_out), pending_n=len(outside),
                                    prior_u_count=prior_u_count, active=active_counts[gate],
                                    active_y=positive_counts[gate])
                    if crosses:
                        first_cross[gate] = snapshot
            if t in budgets:
                expected = targets[gate, t]
                observed = first_cross[gate] if gate in first_cross else snapshot
                for field, value in observed.items():
                    if value != int(expected[field]):
                        raise ValueError(f"{gate}/{t}/{cap} {field}: {value} versus {expected[field]}")
                validated += 1
        history.append(y)
    return validated
