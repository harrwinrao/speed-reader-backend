import math

def bionic_word(word: str) -> str:
    """
    Applies bionic reading formatting to a single word.
    Heuristic:
    - 1-3 characters: first 1 bolded
    - 4 characters: first 2 bolded
    - 5+ characters: first 40-50% bolded
    """
    if not word:
        return ""

    # Handle punctuation attached to word
    prefix = ""
    while word and not word[0].isalnum():
        prefix += word[0]
        word = word[1:]

    suffix = ""
    while word and not word[-1].isalnum():
        suffix = word[-1] + suffix
        word = word[:-1]

    if not word:
        return prefix + suffix

    length = len(word)
    if length <= 3:
        fixation_length = 1
    elif length == 4:
        fixation_length = 2
    else:
        # Bold around 40-50% of the word, rounding up
        fixation_length = math.ceil(length * 0.4)
        # Cap it to a reasonable minimum/maximum if needed,
        # but ceil(length * 0.4) is generally good.

    bold_part = word[:fixation_length]
    rest_part = word[fixation_length:]

    return f"{prefix}<b>{bold_part}</b>{rest_part}{suffix}"

def bionic_reading_format(text: str) -> str:
    """
    Converts a plain text passage into Bionic Reading HTML.
    """
    lines = text.split('\n')
    formatted_lines = []

    for line in lines:
        words = line.split(' ')
        formatted_words = [bionic_word(word) for word in words]
        formatted_lines.append(' '.join(formatted_words))

    return '<br>'.join(formatted_lines)
