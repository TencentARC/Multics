import pandas as pd

from multics.distill.runtime import SampleStream, validation_samples


def test_distributed_sampling_resumes_consumed_cursor():
    dataset = list(range(17))
    world = 4
    baseline = [
        SampleStream(dataset, rank, world, seed=3, workers=0) for rank in range(world)
    ]
    first_epoch = [[stream.next() for _ in range(5)] for stream in baseline]
    assert {row for shard in first_epoch for row in shard} == set(dataset)
    assert sum(map(len, first_epoch)) - len(dataset) == 3

    for rank, reference in enumerate(baseline):
        reference.next()
        restored = SampleStream(dataset, rank, world, seed=3, workers=0, consumed=6)
        assert [restored.next() for _ in range(7)] == [
            reference.next() for _ in range(7)
        ]


def test_validation_excludes_matches_instead_of_only_duplicate_rows():
    class Manifest:
        def __init__(self, matches):
            self.metadata = pd.DataFrame(
                [
                    {
                        f"video_path{player}": f"match_id={match}/player={player}/clip_{index}.mp4"
                        for player in range(1, 5)
                    }
                    for index, match in enumerate(matches)
                ]
            )

    selected, total = validation_samples(
        Manifest(["shared"]), Manifest(["A", "B", "A", "shared"]), 4, 2, seed=0
    )
    assert selected[0] in (0, 2) and selected[1] == 1
    assert total == 3
