from functools import lru_cache

from nltk.stem import WordNetLemmatizer

from typing import List, Union


_lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=10000)
def lemmatize_word(
    word: str,
) -> str:
    """
    Convert a word to its alignment-friendly lemma.

    Only verb lemmatization is used because noun
    lemmatization can damage script alignment.

    Examples:
        survived -> survive
        earned   -> earn
        gated    -> gate

    Preserved:
        teams    -> teams
        friends  -> friends
        ideas    -> ideas
    """

    return _lemmatizer.lemmatize(
        word,
        pos="v",
    )


def lemmatize_tokens(
    words: list[str],
) -> list[str]:
    """
    Lemmatize a list of tokens.
    """

    return [
        lemmatize_word(word)
        for word in words
    ]


def lemmatize_sentences(
    words: List[List[str]],
) -> List[List[str]]:
    """
    Lemmatize a list of sentences (list of list of tokens).
    
    Args:
        words: List of sentences, each sentence is a list of tokens
        
    Returns:
        List of sentences with each token lemmatized
    
    Example:
        >>> lemmatize_sentences([['running', 'dogs'], ['ate', 'apples']])
        [['run', 'dog'], ['eat', 'apple']]
    """
    return [
        [lemmatize_word(word) for word in sentence]
        for sentence in words
    ]



def lemmatize_a_token(
    word: str,
) -> str:
    """
    Lemmatize a single token.

    Example:
        "survived" -> "survive"
    """

    return lemmatize_word(word)