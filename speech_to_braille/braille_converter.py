class BrailleConverter:
    def __init__(self):
        # Grade 1 Braille mapping (Unicode Braille patterns)
        self.alphabet_to_braille = {
            'a': '⠁', 'b': '⠃', 'c': '⠉', 'd': '⠙', 'e': '⠑', 
            'f': '⠋', 'g': '⠛', 'h': '⠓', 'i': '⠊', 'j': '⠚', 
            'k': '⠅', 'l': '⠇', 'm': '⠍', 'n': '⠝', 'o': '⠕', 
            'p': '⠏', 'q': '⠟', 'r': '⠗', 's': '⠎', 't': '⠞', 
            'u': '⠥', 'v': '⠧', 'w': '⠺', 'x': '⠭', 'y': '⠽', 'z': '⠵',
            ' ': ' ', 
            '1': '⠼⠁', '2': '⠼⠃', '3': '⠼⠉', '4': '⠼⠙', '5': '⠼⠑',
            '6': '⠼⠋', '7': '⠼⠛', '8': '⠼⠓', '9': '⠼⠊', '0': '⠼⠚',
            ',': '⠂', ';': '⠆', ':': '⠒', '.': '⠲', '!': '⠖', '?': '⠦',
            '-': '⠤', '(': '⠐⠣', ')': '⠐⠜', "'": '⠄', '"': '⠂⠶'
        }

    def convert_to_braille(self, text):
        if not text:
            return ""
        text = text.lower()
        result = []
        for char in text:
            if char in self.alphabet_to_braille:
                result.append(self.alphabet_to_braille[char])
            else:
                result.append(char) # Keep unknown characters
        return "".join(result)
