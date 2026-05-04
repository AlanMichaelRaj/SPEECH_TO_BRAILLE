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
        
        # Braille ASCII mapping for BRF files
        self.unicode_to_ascii = {
            ' ': ' ', '⠁': 'A', '⠃': 'B', '⠉': 'C', '⠙': 'D', '⠑': 'E', '⠋': 'F', '⠛': 'G', '⠓': 'H', '⠊': 'I', '⠚': 'J',
            '⠅': 'K', '⠇': 'L', '⠍': 'M', '⠝': 'N', '⠕': 'O', '⠏': 'P', '⠟': 'Q', '⠗': 'R', '⠎': 'S', '⠞': 'T',
            '⠥': 'U', '⠧': 'V', '⠺': 'W', '⠭': 'X', '⠽': 'Y', '⠵': 'Z',
            '⠂': ',', '⠆': ';', '⠒': ':', '⠲': '.', '⠖': '!', '⠦': '?', '⠤': '-', '⠐': '"', '⠼': '#',
            '⠁': 'a', '⠃': 'b', '⠉': 'c', '⠙': 'd', '⠑': 'e', '⠋': 'f', '⠛': 'g', '⠓': 'h', '⠊': 'i', '⠚': 'j'
        }
        # Simplified ASCII mapping (Standard Braille ASCII)
        self.ascii_map = " ,'.<>i!&)(*+;:-0123456789abcdefghijklmnopqrstuvwxyz%#@{} "
        # We will use a more robust Unicode to ASCII map
        
        # Create reverse mapping for decryption
        self.braille_to_alphabet = {v: k for k, v in self.alphabet_to_braille.items()}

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

    def to_brf(self, unicode_braille):
        """Converts Unicode Braille to ASCII Braille for .brf files."""
        # Standard Mapping: Unicode 2800-283F to ASCII
        brf_chars = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_"
        res = []
        for char in unicode_braille:
            codepoint = ord(char)
            if 0x2800 <= codepoint <= 0x283F:
                res.append(brf_chars[codepoint - 0x2800])
            else:
                res.append(char)
        return "".join(res)

    def to_stl(self, unicode_braille):
        """Generates a simple STL string for 3D printing Braille."""
        # This is a highly simplified 'pseudo-STL' generator that creates a base plate and cylinders for dots.
        # For the sake of simplicity and no dependencies, we'll return a basic ASCII STL format.
        # Braille cell dimensions (mm)
        dot_spacing = 2.5
        cell_spacing = 6.0
        dot_radius = 0.7
        dot_height = 1.0
        base_height = 2.0
        
        stl = ["solid braille"]
        
        def add_box(x1, y1, z1, x2, y2, z2):
            # Helper to add a box (12 facets)
            # This is verbose, but ensures a valid STL without external libs
            coords = [
                (x1,y1,z1), (x2,y1,z1), (x2,y2,z1), (x1,y2,z1),
                (x1,y1,z2), (x2,y1,z2), (x2,y2,z2), (x1,y2,z2)
            ]
            faces = [
                (0,3,1), (1,3,2), # bottom
                (4,5,7), (5,6,7), # top
                (0,1,4), (1,5,4), # front
                (1,2,5), (2,6,5), # right
                (2,3,6), (3,7,6), # back
                (3,0,7), (0,4,7)  # left
            ]
            for f in faces:
                v1, v2, v3 = coords[f[0]], coords[f[1]], coords[f[2]]
                stl.append(f"facet normal 0 0 0\n  outer loop\n    vertex {v1[0]} {v1[1]} {v1[2]}\n    vertex {v2[0]} {v2[1]} {v2[2]}\n    vertex {v3[0]} {v3[1]} {v3[2]}\n  endloop\nendfacet")

        # Create base plate
        width = len(unicode_braille) * cell_spacing + 4
        add_box(0, 0, 0, width, 10, base_height)
        
        # Add dots
        for i, char in enumerate(unicode_braille):
            code = ord(char) - 0x2800
            if code <= 0: continue
            
            # Map bits to 2x3 grid
            # Bits: 1:0, 2:1, 3:2, 4:3, 5:4, 6:5
            for dot in range(6):
                if (code >> dot) & 1:
                    row = dot % 3
                    col = dot // 3
                    dx = i * cell_spacing + col * dot_spacing + 2
                    dy = row * dot_spacing + 2
                    # Represent dot as a small box for simplicity in STL generation
                    add_box(dx-dot_radius, dy-dot_radius, base_height, dx+dot_radius, dy+dot_radius, base_height+dot_height)
                    
        stl.append("endsolid braille")
        return "\n".join(stl)

    def convert_to_text(self, braille_text):
        if not braille_text:
            return ""
        
        # Handle number indicators (e.g., ⠼⠁ -> 1)
        # Sort keys by length descending to match multi-character patterns first if any
        # But here we only have ⠼ + something
        
        result = []
        i = 0
        while i < len(braille_text):
            # Check for two-character patterns (like numbers)
            if i + 1 < len(braille_text):
                two_char = braille_text[i:i+2]
                if two_char in self.braille_to_alphabet:
                    result.append(self.braille_to_alphabet[two_char])
                    i += 2
                    continue
            
            # Check for single-character patterns
            char = braille_text[i]
            if char in self.braille_to_alphabet:
                result.append(self.braille_to_alphabet[char])
            else:
                result.append(char)
            i += 1
            
        return "".join(result)
