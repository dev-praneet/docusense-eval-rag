# Backend Tests

Use the project virtual environment. From the `backend` directory, run:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

Run one test module:

```bash
python -m unittest tests.test_qdrant_fusion -v
```

Run one test method:

```bash
python -m unittest tests.test_qdrant_fusion.ReciprocalRankFusionTests.test_shared_chunk_ranks_first -v
```

## Writing Tests

Add files named `test_*.py` here. Define a class inheriting from
`unittest.TestCase` and name each test method `test_*`.
Use `setUp()` for fresh per-test data, `tearDown()` for cleanup, and
`unittest.mock.patch` to replace network calls or model inference.
The RRF example uses real LlamaIndex nodes but no external services.

```python
import unittest


class ExampleTests(unittest.TestCase):
    def test_example(self):
        self.assertEqual(2 + 2, 4)
```

## Seeded Data

The starter tests do not read or modify Qdrant, PostgreSQL, or `test_data`.
For later integration tests, use a separate test collection and explicitly
load environment variables when needed. Do not clear the application's
collection in test setup or teardown.

Seeded Qdrant user IDs are metadata only, not registered PostgreSQL accounts.
Testing seeded retrieval through an authenticated API requires matching
account ownership; direct retriever tests can instead supply the seeded IDs.

The existing `backend/test_sessions.py` suite remains separate. It requires
PostgreSQL and can be run from `backend` with:

```bash
python -m unittest test_sessions -v
```