# agents/qa_assistant_agent.py
import re

class QAAssistantAgent:
    """
    Tiny parser for user intents and parameters.
    Returns a dict: {"intent": "PREDICTION"|"OPTIMIZATION"|None,
                     "year": int|None,
                     "plot": "BOTH"|"TEMP_ONLY"|"POWER_ONLY"|None,
                     "grid": (H,W)|None}
    """
    PRED_PAT = re.compile(r"\b(pred(iction)?)\b", re.I)
    OPT_PAT  = re.compile(r"\b(opt(i(mi[sz])?ation)?)\b", re.I)
    YEAR_PAT = re.compile(r"\b(25|2[0-4]|1?\d)\b")  # 0–25 (we’ll clamp later)
    GRID_PAT = re.compile(r"\b(\d+)\s*[x×]\s*(\d+)\b", re.I)

    def parse(self, msg: str):
        m = msg.strip()
        intent = None
        if self.PRED_PAT.search(m): intent = "PREDICTION"
        if self.OPT_PAT.search(m):  intent = "OPTIMIZATION"

        year = None
        y = self.YEAR_PAT.search(m)
        if y:
            year = max(1, min(25, int(y.group(1))))

        plot = None
        ml = m.lower()
        if "temp" in ml and "power" not in ml:
            plot = "TEMP_ONLY"
        elif "power" in ml and "temp" not in ml:
            plot = "POWER_ONLY"
        elif "both" in ml:
            plot = "BOTH"

        grid = None
        g = self.GRID_PAT.search(m)
        if g:
            gh, gw = int(g.group(1)), int(g.group(2))
            grid = (gh, gw)

        return {"intent": intent, "year": year, "plot": plot, "grid": grid}

    def extract_year(self, msg: str):
        y = self.YEAR_PAT.search(msg or "")
        return max(1, min(25, int(y.group(1)))) if y else None

    # Short, safe fallback response when user asks a general question
    def llm_short(self, msg: str) -> str:
        m = msg.strip()
        if not m:
            return "Please type a question."
        return (
            "I can help with **Prediction** or **Optimization**. "
            "Say e.g. *“prediction 20 years on 67x37”* or *“optimize spacing for 1–25 years”.*"
        )