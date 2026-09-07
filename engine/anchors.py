from utils.models import (
    AnchorMatch,
    TracebackStep,
)

MIN_RUN = 3


from utils.scoring import word_idf

def extract_anchors(
    traceback: list[TracebackStep],
    database=None,
) -> list[AnchorMatch]:
    """
    Extract reliable anchors from the traceback.

    An anchor is a consecutive run of MATCH operations.
    Scored based on word rarity (IDF), entities, and numeric presence.
    """

    anchors = []

    run_start = None
    run_start_index = 0
    run_length = 0
    run_score = 0.0

    for i, step in enumerate(traceback):

        if step.operation == "MATCH":

            # Calculate word importance
            word_score = 1.0
            
            if step.segment_word is not None and step.segment_word != -1:
                #ignore this for now, will be implement later
                #word_score += word_idf(step.segment_word)
                
                if database:
                    word_text = step.segment_word
                    # TODO:
                    # Entity weighting postponed until
                    # Entity Lookup V2
                    # if database.entities and word_text in database.entities:
                    #     word_score *= 1.5
                    if word_text.replace('.', '').isdigit():
                        word_score *= 1.5

            if run_start is None:

                run_start = step
                run_start_index = i
                run_length = 1
                run_score = word_score

            else:

                run_length += 1
                run_score += word_score

        else:

            if (
                run_start is not None
                and run_length >= MIN_RUN
            ):

                anchors.append(

                    AnchorMatch(

                        segment_index=run_start.segment_index,

                        master_index=run_start.master_index,

                        run_length=run_length,

                        traceback_start=run_start_index,

                        traceback_end=i - 1,

                        score=round(run_score, 3),

                    )

                )

            run_start = None
            run_length = 0
            run_score = 0.0

    # --------------------------
    # Final run reaches end
    # --------------------------

    if (
        run_start is not None
        and run_length >= MIN_RUN
    ):

        anchors.append(

            AnchorMatch(

                segment_index=run_start.segment_index,

                master_index=run_start.master_index,

                run_length=run_length,

                traceback_start=run_start_index,

                traceback_end=len(traceback) - 1,

                score=round(run_score, 3),

            )

        )

    return anchors