"""Add normalized loitering zone points to each camera."""

from alembic import op
import sqlalchemy as sa

revision = "4ac86bf2d931"
down_revision = "7d6e38756974"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("ip_cams", sa.Column("zone_points", sa.JSON(none_as_null=True), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("ip_cams") as batch:
        batch.drop_column("zone_points")
