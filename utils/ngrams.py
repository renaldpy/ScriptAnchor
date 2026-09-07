from typing import List, Tuple


def generate(word_ids: List[int], n: int) -> List[Tuple[int, Tuple[int, ...]]]:
    """
    Returns

    [
        (0, (17,4,1)),
        (1, (4,1,82))
    ]

    maps each string: 
            (0, ("According", "to", "the"))
            (1, ("to", "the", "United"))

    to it's string ID, In order of rarity
            (0, (417, 3, 1))
            (1, (3, 1, 321))

    """

    return [

        (
            i,
            tuple(word_ids[i:i+n])
        )

        for i in range(len(word_ids)-n+1)

    ]