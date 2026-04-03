# User Prompt Template

Question:
{{user_question}}

Retrieved context:
{{retrieved_context}}

Instructions:
- Use only the retrieved context.
- If evidence conflicts, explain the conflict.
- If evidence is missing, say so explicitly.
- Add citations in [source:<document-id>] format.
