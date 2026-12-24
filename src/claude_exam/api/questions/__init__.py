"""The question bank (`examination`): read, search and create.

Layers: `routers/questions.py` (and the search and import routes) → `QuestionService`
(`service.py`) → `QuestionRepository` (`repository.py`), the only code that touches the
collection. A question's content is never changed or deleted through the API; the only
writes after an insert are the pipeline's hold flag (`questions/hold.py`).
"""
