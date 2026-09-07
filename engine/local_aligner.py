from utils.models import TracebackStep

# ==========================================================
# Constants
# ==========================================================

MATCH_SCORE = 2
SUB_SCORE = -1
GAP_SCORE = -2

DIAGONAL = 0
UP = 1
LEFT = 2


# ==========================================================
# Matrix Initialisation
# ==========================================================

def initialise_matrix(rows: int, cols: int):

    matrix = [
        [0] * cols
        for _ in range(rows)
    ]

    # First column
    for row in range(1, rows):
        matrix[row][0] = row * GAP_SCORE

    # First row
    for col in range(1, cols):
        matrix[0][col] = col * GAP_SCORE

    return matrix


def initialise_directions(rows: int, cols: int):

    directions = [
        [None] * cols
        for _ in range(rows)
    ]

    for row in range(1, rows):
        directions[row][0] = UP

    for col in range(1, cols):
        directions[0][col] = LEFT

    return directions


# ==========================================================
# Cell Scoring
# ==========================================================

from utils.scoring import word_idf

def score_cell(
    scores,
    segment_ids,
    master_ids,
    row,
    col,
    database=None,
):

    segment_word = segment_ids[row - 1]
    master_word = master_ids[col - 1]

    if segment_word == -1:
        match = 0
    elif segment_word == master_word:
        # Base match score
        match = MATCH_SCORE
        
        # Dynamic weighting based on word importance
        if database:
            # 1. Add IDF bonus
            match += word_idf(database, segment_word)
            
            # 2. Add Entity multiplier
            word_text = database.id_to_word[segment_word]
            if database.entities and word_text in database.entities:
                match *= 1.5
                
            # 3. Add Number multiplier
            if word_text.replace('.', '').isdigit():
                match *= 1.5
    else:
        match = SUB_SCORE

    diagonal = scores[row - 1][col - 1] + match
    up = scores[row - 1][col] + GAP_SCORE
    left = scores[row][col - 1] + GAP_SCORE

    best = diagonal
    direction = DIAGONAL

    if up > best:
        best = up
        direction = UP

    if left > best:
        best = left
        direction = LEFT

    return best, direction


# ==========================================================
# Build Score Matrix
# ==========================================================

def build_score_matrix(
    segment_ids,
    master_ids,
    database=None,
):

    rows = len(segment_ids) + 1
    cols = len(master_ids) + 1

    scores = initialise_matrix(rows, cols)
    directions = initialise_directions(rows, cols)

    for row in range(1, rows):

        for col in range(1, cols):

            score, direction = score_cell(
                scores,
                segment_ids,
                master_ids,
                row,
                col,
                database,
            )

            scores[row][col] = score
            directions[row][col] = direction

    return scores, directions


# ==========================================================
# Traceback
# ==========================================================

def traceback(
    directions,
    segment_ids,
    master_ids,
):

    row = len(segment_ids)
    col = len(master_ids)

    path = []

    while row > 0 or col > 0:

        direction = directions[row][col]

        # -------------------------
        # Match / Substitution
        # -------------------------

        if direction == DIAGONAL:

            segment_word = segment_ids[row - 1]
            master_word = master_ids[col - 1]

            if segment_word == master_word:

                operation = "MATCH"

            elif segment_word == -1:

                operation = "UNK"

            else:

                operation = "SUB"

            path.append(

                TracebackStep(

                    segment_index=row - 1,
                    master_index=col - 1,

                    segment_word=segment_word,
                    master_word=master_word,

                    operation=operation,

                )

            )

            row -= 1
            col -= 1

        # -------------------------
        # Deletion
        # -------------------------

        elif direction == UP:

            path.append(

                TracebackStep(

                    segment_index=row - 1,
                    master_index=None,

                    segment_word=segment_ids[row - 1],
                    master_word=None,

                    operation="DEL",

                )

            )

            row -= 1

        # -------------------------
        # Insertion
        # -------------------------

        elif direction == LEFT:

            path.append(

                TracebackStep(

                    segment_index=None,
                    master_index=col - 1,

                    segment_word=None,
                    master_word=master_ids[col - 1],

                    operation="INS",

                )

            )

            col -= 1

        else:
            break

    path.reverse()

    return path


# ==========================================================
# Debug
# ==========================================================

def print_matrix(matrix):

    for row in matrix:

        print(
            " ".join(
                f"{cell:>4}"
                for cell in row
            )
        )


def print_directions(directions):

    symbols = {

        None: ".",
        DIAGONAL: "↖",
        UP: "↑",
        LEFT: "←",

    }

    for row in directions:

        print(

            " ".join(
                symbols[cell]
                for cell in row
            )

        )


def print_traceback(
    path,
    database,
):

    print()

    print("=" * 80)
    print("TRACEBACK")
    print("=" * 80)

    for step in path:

        if (
            step.segment_word is None
            or step.segment_word == -1
        ):
            left = "-"
        else:
            left = database.id_to_word[step.segment_word]

        if (
            step.master_word is None
            or step.master_word == -1
        ):
            right = "-"
        else:
            right = database.id_to_word[step.master_word]

        print(
            f"{step.operation:<6}"
            f"{left:<20}"
            f"{right}"
        )