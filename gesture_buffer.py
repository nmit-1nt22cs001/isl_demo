# gesture_buffer.py

class GestureBuffer:
    def __init__(self):
        self.buffer = []
        self.recording = False

    def update(self, label):
        """
        Returns:
            None → keep collecting
            string → completed word
        """

        if label == "STOP":
            if not self.recording:
                # First STOP → start buffering
                self.recording = True
                self.buffer = []
                print("🟢 Buffer started...")
                return None
            else:
                # Second STOP → stop & return word
                self.recording = False
                word = "".join(self.buffer)
                self.buffer = []
                print("🔴 Buffer stopped:", word)
                return word

        # If recording, add character
        if self.recording:
            self.buffer.append(label)
            print("➕ Added to buffer:", label)

        return None
