"""Match filtered inference rows to the original WAN metadata row IDs."""


def csv_prefix_indices(identities, count):
    """Select the literal source prefix; reject filtered or reordered inputs."""
    if count < 1 or len(identities) < count:
        raise ValueError("Not enough CSV rows for the requested prefix")
    indices = list(range(count))
    if [item["source_row"] for item in identities[:count]] != indices:
        raise ValueError("csv-first requires original CSV rows 0..count-1 in order")
    return indices


def source_identifiers(filtered, source, players):
    def key(row):
        return tuple(str(row[f"video_path{p}"]) for p in range(1, players + 1)) + (
            str(row.get("start_frame", "")),
        )

    lookup = {}
    output_ids = set()
    for index, row in enumerate(source):
        identity = key(row)
        output_id = (
            int(row["case_id"]) if str(row.get("case_id", "")).strip() else index
        )
        if identity in lookup or output_id in output_ids:
            raise ValueError(
                "Source CSV must have unique sample identities and output IDs"
            )
        lookup[identity] = {"source_row": index, "output_index": output_id}
        output_ids.add(output_id)
    return [lookup[key(row)] for row in filtered]
