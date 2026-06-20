import re

class VoiceCommandParser:
    """
    Parses natural language voice transcripts into structured command dictionaries.
    Example: "Find the bottle" -> {'action': 'find', 'target': 'bottle'}
    """
    def __init__(self):
        # Composite phrases checked before single-token patterns
        self.composite_mappings = [
            (r'\b(return home|go home|go back home|return to home|return to start|come back home)\b', 'return_home', None),
            (r'\b(navigate home|drive home|head home)\b', 'return_home', None),
        ]

        self.action_mappings = [
            (r'\b(find|locate|search|seek|where is)\b', 'find'),
            (r'\b(pick up|grab|pickup|lift|collect|retrieve)\b', 'pickup'),
            (r'\b(go to|navigate to|move to|drive to|travel to|head to)\b', 'navigate'),
            (r'\b(tuck|fold|park|retract)\b', 'tuck_arm'),
            (r'\b(stop|halt|cancel|abort)\b', 'stop'),
        ]

        self.target_mappings = [
            (r'\b(bottle|cylinder|cup|flask)\b', 'bottle'),
            (r'\b(table|desk|counter)\b', 'table'),
            (r'\b(home|start|origin)\b', 'home'),
            (r'\b(obstacle|wall|box)\b', 'obstacle'),
        ]

    def parse(self, text):
        """
        Parses text input and returns:
        {'action': str|None, 'target': str|None, 'error': str|None}
        """
        if not text or not text.strip():
            return {'action': None, 'target': None, 'error': 'Empty command.'}

        cleaned_text = text.lower().strip()
        cleaned_text = re.sub(r'[^\w\s-]', '', cleaned_text)

        action = None
        target = None
        error = None

        for pattern, action_type, fixed_target in self.composite_mappings:
            if re.search(pattern, cleaned_text):
                action = action_type
                target = fixed_target
                break

        if action is None:
            for pattern, action_type in self.action_mappings:
                if re.search(pattern, cleaned_text):
                    action = action_type
                    break

        if target is None:
            for pattern, target_name in self.target_mappings:
                if re.search(pattern, cleaned_text):
                    target = target_name
                    break

        if action is None:
            error = (
                f"Could not understand '{text}'. "
                "Try: 'Find the bottle', 'Navigate to the bottle', "
                "'Pick up the bottle', 'Return home'."
            )
        elif action == 'navigate' and target is None:
            error = "Navigate where? Try: 'Navigate to the bottle' or 'Navigate to the table'."
        elif action == 'find' and target is None:
            target = 'bottle'  # sensible default for demo

        print(f"[Parser] Cleaned: \"{cleaned_text}\" -> Action='{action}', Target='{target}'"
              + (f", Error='{error}'" if error else ""))

        return {'action': action, 'target': target, 'error': error}
