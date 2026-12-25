import math
import os


def drop_contained(pool):
    """Keep only subsets that no other subset in the pool contains."""
    ordered = sorted(pool, key=lambda item: -item.bit_count())
    survivors = []
    for item in ordered:
        if not any(item & ~kept == 0 for kept in survivors):
            survivors.append(item)
    return survivors


def minimum_cover(width, given):
    everything = (1 << width) - 1
    pool = [item for item in set(given) if item]
    reached = 0
    for item in pool:
        reached |= item
    if reached != everything:
        return -1
    pool = drop_contained(pool)

    # A member reachable through a single subset forces that subset.
    forced_count = 0
    left = everything
    while left:
        hits = [0] * width
        only = [0] * width
        for item in pool:
            inside = item & left
            while inside:
                low = inside & -inside
                member = low.bit_length() - 1
                hits[member] += 1
                only[member] = item
                inside ^= low
        must_take = {only[m] for m in range(width) if hits[m] == 1}
        if not must_take:
            break
        for item in must_take:
            if item & left:
                forced_count += 1
                left &= ~item
        pool = [item for item in pool if item & left]
    if not left:
        return forced_count
    pool = drop_contained(list({item & left for item in pool}))

    # Relabel members hardest-first into the low bits: fewest subsets
    # covering them, then the smallest set of members sharing a subset.
    cover_count = [0] * width
    neighbours = [0] * width
    for item in pool:
        inside = item
        while inside:
            low = inside & -inside
            member = low.bit_length() - 1
            cover_count[member] += 1
            neighbours[member] |= item
            inside ^= low
    ranking = sorted(
        (m for m in range(width) if left >> m & 1),
        key=lambda m: (cover_count[m], (neighbours[m] & left).bit_count()),
    )
    relabel = {member: 1 << place for place, member in enumerate(ranking)}
    relabelled = []
    for item in pool:
        rebuilt = 0
        inside = item
        while inside:
            low = inside & -inside
            rebuilt |= relabel[low.bit_length() - 1]
            inside ^= low
        relabelled.append(rebuilt)
    pool = relabelled
    members = len(ranking)
    left = (1 << members) - 1
    widest = max(item.bit_count() for item in pool)

    options = [[] for _ in range(members)]
    neighbours = [0] * members
    for item in pool:
        inside = item
        while inside:
            low = inside & -inside
            member = low.bit_length() - 1
            options[member].append(item)
            neighbours[member] |= item
            inside ^= low
    options = [tuple(group) for group in options]

    # Greedy upper bound.
    rest = left
    greedy_size = 0
    while rest:
        pick = max(pool, key=lambda item: (item & rest).bit_count())
        greedy_size += 1
        rest &= ~pick

    # Primal-dual pass: lift every uncovered member's weight evenly
    # until a subset's weights sum to one, take it, and repeat. The
    # weights are dual feasible, so they lower-bound every cover, and
    # the subsets taken form a cover of their own.
    weight = [0.0] * members
    load = [0.0] * len(pool)
    rest = left
    dual_size = 0
    while rest:
        tightest = -1
        smallest_lift = 1e18
        for index, item in enumerate(pool):
            inside = (item & rest).bit_count()
            if inside:
                lift = (1.0 - load[index]) / inside
                if lift < smallest_lift:
                    smallest_lift = lift
                    tightest = index
        bits = rest
        while bits:
            low = bits & -bits
            weight[low.bit_length() - 1] += smallest_lift
            bits ^= low
        for index, item in enumerate(pool):
            load[index] += smallest_lift * (item & rest).bit_count()
        dual_size += 1
        rest &= ~pool[tightest]
    ceiling = min(greedy_size, dual_size)

    # Chunk tables so a mask's total weight is a few lookups.
    chunks = []
    for start in range(0, members, 8):
        chunk = [0.0]
        for member in range(start, min(start + 8, members)):
            value = weight[member]
            chunk += [entry + value for entry in chunk]
        chunks.append(chunk)

    def packing(mask, cap):
        tally = 0
        available = mask
        while available:
            member = (available & -available).bit_length() - 1
            tally += 1
            if tally > cap:
                return tally
            available &= ~neighbours[member]
        return tally

    floor = max(
        -(-members // widest),
        packing(left, members),
        math.ceil(sum(weight) - 1e-9),
    )
    if floor >= ceiling:
        return forced_count + ceiling

    dead = {}

    def attempt(mask, allowance, remaining):
        if not mask:
            return True
        if allowance == 0 or remaining > allowance * widest:
            return False
        known = dead.get(mask)
        if known is not None and known >= allowance:
            return False
        # Packing bound inlined, since it runs at every node.
        tally = 0
        available = mask
        while available:
            member = (available & -available).bit_length() - 1
            tally += 1
            if tally > allowance:
                dead[mask] = allowance
                return False
            available &= ~neighbours[member]
        total = 0.0
        shift = 0
        for chunk in chunks:
            total += chunk[(mask >> shift) & 255]
            shift += 8
        if total > allowance + 1e-9:
            dead[mask] = allowance
            return False
        member = (mask & -mask).bit_length() - 1
        for candidate in options[member]:
            gained = candidate & mask
            if attempt(mask & ~gained, allowance - 1, remaining - gained.bit_count()):
                return True
        if dead.get(mask, -1) < allowance:
            dead[mask] = allowance
        return False

    for allowance in range(floor, ceiling):
        if attempt(left, allowance, members):
            return forced_count + allowance
    return forced_count + ceiling


def main():
    source = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    target = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    filename = os.listdir(source)[0]
    with open(os.path.join(source, filename), "rb") as stream:
        values = list(map(int, stream.read().split()))
    cursor = 1
    lines = []
    for _ in range(values[0]):
        width = values[cursor]
        how_many = values[cursor + 1]
        cursor += 2
        given = []
        for _ in range(how_many):
            count = values[cursor]
            cursor += 1
            mask = 0
            for _ in range(count):
                mask |= 1 << values[cursor]
                cursor += 1
            given.append(mask)
        lines.append(str(minimum_cover(width, given)))
    os.makedirs(target, exist_ok=True)
    with open(os.path.join(target, filename[:-3] + ".out"), "w") as stream:
        stream.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
