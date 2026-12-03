import os
from pathlib import Path
from sqlalchemy import create_engine, ForeignKey, String, Text, Integer, Float, inspect, text, event
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

DB_PATH = Path(os.getenv('LLM_CHAT_DB', str(Path.home() / '.llm-chat-starter' / 'chat.db')))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
engine = create_engine(f'sqlite:///{DB_PATH.as_posix()}', connect_args={'check_same_thread': False})

@event.listens_for(engine, 'connect')
def enable_sqlite_foreign_keys(connection, _record):
    cursor = connection.cursor()
    try:
        cursor.execute('PRAGMA foreign_keys=ON')
    finally:
        cursor.close()

SessionLocal = sessionmaker(engine, expire_on_commit=False)

class Base(DeclarativeBase):
    pass

class Provider(Base):
    __tablename__ = 'providers'
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    kind: Mapped[str] = mapped_column(String(20), default='generic')
    base_url: Mapped[str] = mapped_column(String(500))
    api_key_env: Mapped[str | None] = mapped_column(String(120), nullable=True)

class ModelWindowPreference(Base):
    __tablename__ = 'model_window_preferences'
    provider_id: Mapped[int] = mapped_column(ForeignKey('providers.id'), primary_key=True)
    model: Mapped[str] = mapped_column(String(250), primary_key=True)
    context_length: Mapped[int] = mapped_column(Integer)
    model_key: Mapped[str] = mapped_column(String(250))

class Conversation(Base):
    __tablename__ = 'conversations'
    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(String(200), default='New conversation')
    provider_id: Mapped[int | None] = mapped_column(ForeignKey('providers.id'), nullable=True)
    model: Mapped[str] = mapped_column(String(200), default='')
    system_prompt: Mapped[str] = mapped_column(Text, default='')
    temperature: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    context_budget: Mapped[int | None] = mapped_column(Integer, nullable=True)
    rag_mode: Mapped[str] = mapped_column(String(12), default='always')
    enabled_tools_json: Mapped[str] = mapped_column(Text, default='[]')
    repository_root: Mapped[str | None] = mapped_column(Text, nullable=True)
    repository_index_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    reasoning_mode: Mapped[str] = mapped_column(String(12), default='default')
    documents: Mapped[list['ConversationDocument']] = relationship(back_populates='conversation', cascade='all, delete-orphan')
    messages: Mapped[list['Message']] = relationship(back_populates='conversation', cascade='all, delete-orphan', order_by='Message.id')

class Message(Base):
    __tablename__ = 'messages'
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey('conversations.id'), index=True)
    role: Mapped[str] = mapped_column(String(20))
    content: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default='complete')
    model: Mapped[str | None] = mapped_column(String(200), nullable=True)
    reasoning_text: Mapped[str] = mapped_column(Text, default='')
    reasoning_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    token_usage_json: Mapped[str] = mapped_column(Text, default='[]')
    request_context_budget: Mapped[int | None] = mapped_column(Integer, nullable=True)
    omitted_messages: Mapped[int] = mapped_column(Integer, default=0)
    omitted_sources: Mapped[int] = mapped_column(Integer, default=0)
    conversation: Mapped[Conversation] = relationship(back_populates='messages')
    images: Mapped[list['MessageImage']] = relationship(back_populates='message', cascade='all, delete-orphan')
    tool_events: Mapped[list['ToolExecution']] = relationship(cascade='all, delete-orphan')
    sources: Mapped[list['MessageSource']] = relationship(cascade='all, delete-orphan')

class ToolExecution(Base):
    __tablename__ = 'tool_executions'
    id: Mapped[int] = mapped_column(primary_key=True)
    message_id: Mapped[int] = mapped_column(ForeignKey('messages.id'), index=True)
    name: Mapped[str] = mapped_column(String(100))
    arguments_json: Mapped[str] = mapped_column(Text)
    result_json: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20))

class MessageImage(Base):
    __tablename__ = 'message_images'
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey('conversations.id'), index=True)
    message_id: Mapped[int | None] = mapped_column(ForeignKey('messages.id'), nullable=True, index=True)
    storage_name: Mapped[str] = mapped_column(String(80), unique=True)
    filename: Mapped[str] = mapped_column(String(200))
    media_type: Mapped[str] = mapped_column(String(40))
    message: Mapped[Message | None] = relationship(back_populates='images')

class EmbeddingConfig(Base):
    __tablename__ = 'embedding_config'
    id: Mapped[int] = mapped_column(primary_key=True)
    base_url: Mapped[str] = mapped_column(String(500), default='http://127.0.0.1:1234/v1')
    model: Mapped[str] = mapped_column(String(200), default='')
    api_key_env: Mapped[str | None] = mapped_column(String(120), nullable=True)

class DocumentChunk(Base):
    __tablename__ = 'document_chunks'
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey('conversation_documents.id', ondelete='CASCADE'), index=True)
    chunk_index: Mapped[int] = mapped_column(Integer)
    start_line: Mapped[int] = mapped_column(Integer)
    end_line: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    vector_json: Mapped[str] = mapped_column(Text)
    embedding_key: Mapped[str] = mapped_column(String(700))

class MessageSource(Base):
    __tablename__ = 'message_sources'
    id: Mapped[int] = mapped_column(primary_key=True)
    message_id: Mapped[int] = mapped_column(ForeignKey('messages.id'), index=True)
    reference: Mapped[str] = mapped_column(String(20))
    filename: Mapped[str] = mapped_column(String(200))
    start_line: Mapped[int] = mapped_column(Integer)
    end_line: Mapped[int] = mapped_column(Integer)
    excerpt: Mapped[str] = mapped_column(Text)

class ConversationDocument(Base):
    __tablename__ = 'conversation_documents'
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[int] = mapped_column(ForeignKey('conversations.id'), index=True)
    filename: Mapped[str] = mapped_column(String(200))
    content: Mapped[str] = mapped_column(Text)
    mode: Mapped[str] = mapped_column(String(20), default='direct')
    conversation: Mapped[Conversation] = relationship(back_populates='documents')
    chunks: Mapped[list['DocumentChunk']] = relationship(cascade='all, delete-orphan')

def init_db():
    Base.metadata.create_all(engine)
    # Lightweight additive migration for existing installations (no data deletion).
    with engine.begin() as conn:
        # Existing local LM Studio connections remain usable. This is a one-time
        # migration of known legacy localhost:1234 connections; new connections
        # use an explicit user-selected provider type instead of URL guessing.
        if 'kind' not in {col['name'] for col in inspect(conn).get_columns('providers')}:
            conn.execute(text("ALTER TABLE providers ADD COLUMN kind VARCHAR(20) NOT NULL DEFAULT 'generic'"))
            conn.execute(text("""UPDATE providers SET kind = 'lm_studio'
                WHERE lower(base_url) IN (:a, :b, :c)"""), {
                    'a': 'http://127.0.0.1:1234/v1',
                    'b': 'http://localhost:1234/v1',
                    'c': 'http://[::1]:1234/v1',
                })
        for column in ('repository_root', 'repository_index_json'):
            if column not in {col['name'] for col in inspect(conn).get_columns('conversations')}:
                conn.execute(text(f'ALTER TABLE conversations ADD COLUMN {column} TEXT'))
        if 'rag_mode' not in {col['name'] for col in inspect(conn).get_columns('conversations')}:
            conn.execute(text("ALTER TABLE conversations ADD COLUMN rag_mode VARCHAR(12) NOT NULL DEFAULT 'always'"))
        if 'context_budget' not in {col['name'] for col in inspect(conn).get_columns('conversations')}:
            conn.execute(text('ALTER TABLE conversations ADD COLUMN context_budget INTEGER'))
        if 'enabled_tools_json' not in {col['name'] for col in inspect(conn).get_columns('conversations')}:
            conn.execute(text("ALTER TABLE conversations ADD COLUMN enabled_tools_json TEXT NOT NULL DEFAULT '[]'"))
        if 'reasoning_mode' not in {col['name'] for col in inspect(conn).get_columns('conversations')}:
            conn.execute(text("ALTER TABLE conversations ADD COLUMN reasoning_mode VARCHAR(12) NOT NULL DEFAULT 'default'"))
        if 'reasoning_text' not in {col['name'] for col in inspect(conn).get_columns('messages')}:
            conn.execute(text("ALTER TABLE messages ADD COLUMN reasoning_text TEXT NOT NULL DEFAULT ''"))
        if 'reasoning_seconds' not in {col['name'] for col in inspect(conn).get_columns('messages')}:
            conn.execute(text("ALTER TABLE messages ADD COLUMN reasoning_seconds FLOAT"))
        if 'token_usage_json' not in {col['name'] for col in inspect(conn).get_columns('messages')}:
            conn.execute(text("ALTER TABLE messages ADD COLUMN token_usage_json TEXT NOT NULL DEFAULT '[]'"))
        if 'request_context_budget' not in {col['name'] for col in inspect(conn).get_columns('messages')}:
            conn.execute(text('ALTER TABLE messages ADD COLUMN request_context_budget INTEGER'))
        message_columns = {col['name'] for col in inspect(conn).get_columns('messages')}
        if 'omitted_messages' not in message_columns:
            conn.execute(text('ALTER TABLE messages ADD COLUMN omitted_messages INTEGER NOT NULL DEFAULT 0'))
        if 'omitted_sources' not in message_columns:
            conn.execute(text('ALTER TABLE messages ADD COLUMN omitted_sources INTEGER NOT NULL DEFAULT 0'))
        violation = conn.exec_driver_sql('PRAGMA foreign_key_check').first()
        if violation is not None:
            table, rowid, parent, _ = violation
            raise RuntimeError(
                f'Existing database has an invalid foreign key in {table} (row {rowid}, parent {parent}). '
                'Back up the database and repair the inconsistent record before restarting. No records were deleted.'
            )
    with SessionLocal() as db:
        if not db.query(Provider).count():
            db.add(Provider(name='LM Studio', kind='lm_studio', base_url='http://127.0.0.1:1234/v1'))
            db.commit()

