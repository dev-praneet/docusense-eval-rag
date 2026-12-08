from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from dotenv import load_dotenv

from ingest import load_and_chunk_documents
from vector_db import index_nodes

TEST_DATA_DIR = Path(__file__).resolve().parent / "test_data"
SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt"}


def seed_test_data() -> int:
    if not TEST_DATA_DIR.is_dir():
        raise ValueError(f"Test data directory '{TEST_DATA_DIR}' does not exist.")

    indexed_chunks = 0
    for tenant_dir in sorted(path for path in TEST_DATA_DIR.iterdir() if path.is_dir()):
        tenant_id = tenant_dir.name
        user_id = uuid5(NAMESPACE_URL, f"test-user:{tenant_id}").hex
        files = sorted(
            path
            for path in tenant_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        for file_path in files:
            relative_path = file_path.relative_to(TEST_DATA_DIR).as_posix()
            document_id = uuid5(NAMESPACE_URL, relative_path).hex
            print(f"\nIndexing {relative_path} for tenant '{tenant_id}' and user '{user_id}'...")
            nodes = load_and_chunk_documents(
                str(file_path),
                document_id=document_id,
                user_id=user_id,
                tenant_id=tenant_id,
            )
            indexed_chunks += index_nodes(nodes)

    if indexed_chunks == 0:
        raise ValueError(f"No supported documents found under '{TEST_DATA_DIR}'.")

    print(f"\nIndexed {indexed_chunks} chunks from '{TEST_DATA_DIR}'.")
    return indexed_chunks


if __name__ == "__main__":
    load_dotenv()
    seed_test_data()
