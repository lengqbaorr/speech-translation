import queue

import customtkinter as ctk


class SubtitleWindow:
    def __init__(
        self,
        result_queue: queue.Queue,
        status_queue: queue.Queue,
    ) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.root = ctk.CTk()
        self.root.title("Speech Translation")
        self.root.geometry("600x400")
        self.root.attributes("-topmost", True)

        self.result_queue = result_queue
        self.status_queue = status_queue

        self.status_label = ctk.CTkLabel(
            self.root,
            text="Starting...",
            font=("Arial", 14),
            text_color="gray",
        )
        self.status_label.pack(pady=(20, 10))

        self.original_frame = ctk.CTkFrame(self.root)
        self.original_frame.pack(fill="x", padx=20, pady=5)

        self.original_label = ctk.CTkLabel(
            self.original_frame,
            text="English:",
            font=("Arial", 12),
            anchor="w",
        )
        self.original_label.pack(padx=10, pady=(5, 0), anchor="w")

        self.original_text = ctk.CTkTextbox(
            self.original_frame,
            height=100,
            font=("Arial", 14),
        )
        self.original_text.pack(fill="x", padx=10, pady=5)

        self.translated_frame = ctk.CTkFrame(self.root)
        self.translated_frame.pack(fill="x", padx=20, pady=5)

        self.translated_label = ctk.CTkLabel(
            self.translated_frame,
            text="Vietnamese:",
            font=("Arial", 12),
            anchor="w",
        )
        self.translated_label.pack(padx=10, pady=(5, 0), anchor="w")

        self.translated_text = ctk.CTkTextbox(
            self.translated_frame,
            height=100,
            font=("Arial", 14),
        )
        self.translated_text.pack(fill="x", padx=10, pady=5)

    def _poll_queues(self) -> None:
        while not self.status_queue.empty():
            status = self.status_queue.get_nowait()
            self.status_label.configure(text=status)

        while not self.result_queue.empty():
            data = self.result_queue.get_nowait()
            original = data.get("original_text", "")
            translated = data.get("translated_text", "")
            self._update_subtitle(original, translated)

        self.root.after(100, self._poll_queues)

    MAX_HISTORY = 20

    def _update_subtitle(self, original: str, translated: str) -> None:
        self.original_text.insert("end", original + "\n")
        self.original_text.see("end")

        self.translated_text.insert("end", translated + "\n")
        self.translated_text.see("end")

        for textbox in (self.original_text, self.translated_text):
            content = textbox.get("1.0", "end")
            lines = content.count("\n")
            if lines > self.MAX_HISTORY:
                textbox.delete("1.0", f"{lines - self.MAX_HISTORY}.0")

    def run(self) -> None:
        self.root.after(100, self._poll_queues)
        self.root.mainloop()
