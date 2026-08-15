revision = "0001_init"
down_revision = None
branch_labels = None
depends_on = None

from alembic import op
import sqlalchemy as sa


def upgrade() -> None:
    op.create_table(
        "events",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("ts", sa.DateTime(timezone=True)),
        sa.Column("kind", sa.String(64)),
        sa.Column("payload", sa.Text()),
    )
    op.create_table(
        "orders",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("intent_id", sa.String(64)),
        sa.Column("idempotency_key", sa.String(128)),
        sa.Column("symbol", sa.String(16)),
        sa.Column("side", sa.String(8)),
        sa.Column("quantity", sa.Float()),
        sa.Column("status", sa.String(32)),
        sa.Column("broker_order_id", sa.String(128), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True)),
        sa.Column("updated_at", sa.DateTime(timezone=True)),
        sa.Column("json", sa.Text()),
    )
    op.create_index("ix_orders_idempotency_key", "orders", ["idempotency_key"], unique=True)
    op.create_table(
        "fills",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("order_id", sa.String(64)),
        sa.Column("symbol", sa.String(16)),
        sa.Column("quantity", sa.Float()),
        sa.Column("price", sa.Float()),
        sa.Column("fee", sa.Float()),
        sa.Column("ts", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "positions",
        sa.Column("symbol", sa.String(16), primary_key=True),
        sa.Column("quantity", sa.Float()),
        sa.Column("avg_price", sa.Float()),
        sa.Column("updated_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "kill_switch",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("engaged", sa.Boolean(), default=False),
        sa.Column("reason", sa.Text()),
        sa.Column("updated_at", sa.DateTime(timezone=True)),
    )
    op.create_table(
        "audit",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("ts", sa.DateTime(timezone=True)),
        sa.Column("actor", sa.String(64)),
        sa.Column("action", sa.String(64)),
        sa.Column("detail", sa.Text()),
    )


def downgrade() -> None:
    op.drop_table("audit")
    op.drop_table("kill_switch")
    op.drop_table("positions")
    op.drop_table("fills")
    op.drop_table("orders")
    op.drop_table("events")
