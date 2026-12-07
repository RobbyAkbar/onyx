"""merge local heads with the December 2026 upstream sync

Revision ID: c5e9a2d7f3b1
Revises: f4b8d1e6a3c2, a466739e2e2a
Create Date: 2026-12-07 00:00:00.000000

Pure merge migration. The upstream sync of 2026-12-07 brought in a466739e2e2a
(split_llm_providers_by_purpose) as the upstream head, parallel to our prior
merge f4b8d1e6a3c2, which carries emit_documents on mcp_server. This reunites
them so `alembic upgrade head` resolves to a single head. No schema changes.
"""

from alembic import op  # noqa: F401
import sqlalchemy as sa  # noqa: F401

# revision identifiers, used by Alembic.
revision = "c5e9a2d7f3b1"
down_revision = ("f4b8d1e6a3c2", "a466739e2e2a")
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
