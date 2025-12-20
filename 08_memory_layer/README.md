# Memory Layer - Advanced AI Memory Systems

Memory Layer is a sophisticated memory management system for AI applications that mimics human-like memory structures to provide context-aware, personalized, and intelligent interactions. This implementation demonstrates how to build persistent memory systems that enable AI agents to learn, remember, and evolve over time through different types of memory storage and retrieval mechanisms.

## 📚 Overview

AI Memory Systems are transformative because:
- 🧠 **Human-like Memory**: Implement STM and LTM like human cognition
- 🔄 **Context Continuity**: Maintain context across sessions and conversations
- 📚 **Knowledge Accumulation**: Build persistent knowledge bases over time
- 🎯 **Personalization**: Remember user preferences and interaction patterns
- 🔍 **Intelligent Retrieval**: Access relevant memories based on context
- ⚡ **Performance Optimization**: Efficient memory access and storage

## 🏗️ Memory Layer Architecture

```
User Input → Context Analysis → Memory Retrieval → Processing → Memory Storage → Response
    ↓             ↓               ↓               ↓           ↓              ↓
Query Text   Intent/Entity    STM + LTM        AI Model    Update Memory  Contextual
+ History    Recognition      Lookup           + Context   + New Info     Response
```

## 📋 Memory Types and Components

| Memory Type | Duration | Storage | Retrieval Method | Use Case |
|-------------|----------|---------|------------------|----------|
| **Short Term Memory (STM)** | Session-based | In-memory/Redis | Recent context | Current conversation |
| **Factual Memory** | Permanent | Vector DB | Semantic search | Facts and knowledge |
| **Episodic Memory** | Permanent | Time-indexed DB | Temporal queries | Personal experiences |
| **Semantic Memory** | Permanent | Graph DB | Concept relations | Abstract knowledge |
| **Working Memory** | Temporary | Cache | Fast access | Active processing |

## 🎯 1. Short Term Memory (STM) System

### **Definition**: Temporary memory that holds information during active sessions and immediate task execution.

### **STM Architecture Flow**:
```
Session Start → Context Buffer → Active Processing → Memory Updates → Session End
      ↓             ↓              ↓                 ↓               ↓
  Initialize    Conversation    Real-time         Buffer          Persist
  Buffer        History         Context           Updates         Important
                                                                  Items
```

### **STM Implementation**:

#### **Short Term Memory Manager**:
```python
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from collections import deque
import json
import redis
from enum import Enum

class MemoryType(Enum):
    CONVERSATION = "conversation"
    CONTEXT = "context"
    TASK_STATE = "task_state"
    PREFERENCES = "preferences"
    WORKING_DATA = "working_data"

@dataclass
class MemoryItem:
    """Individual memory item with metadata"""
    content: Any
    memory_type: MemoryType
    timestamp: datetime
    importance: float = 0.5  # 0.0 to 1.0
    source: str = "user"
    metadata: Dict[str, Any] = field(default_factory=dict)
    access_count: int = 0
    last_accessed: datetime = field(default_factory=datetime.now)

class ShortTermMemory:
    """Short-term memory system for active sessions"""
    
    def __init__(
        self, 
        session_id: str,
        max_items: int = 100,
        ttl_hours: int = 24,
        redis_client: Optional[redis.Redis] = None
    ):
        self.session_id = session_id
        self.max_items = max_items
        self.ttl_seconds = ttl_hours * 3600
        self.redis_client = redis_client
        
        # In-memory storage for fast access
        self.memory_buffer: deque = deque(maxlen=max_items)
        self.context_window: List[MemoryItem] = []
        self.active_context: Dict[str, Any] = {}
        
        # Load existing session data if available
        self._load_session_data()
    
    def add_memory(
        self, 
        content: Any, 
        memory_type: MemoryType,
        importance: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None
    ) -> MemoryItem:
        """Add new memory item to STM"""
        
        memory_item = MemoryItem(
            content=content,
            memory_type=memory_type,
            timestamp=datetime.now(),
            importance=importance,
            metadata=metadata or {},
            source="system" if memory_type == MemoryType.TASK_STATE else "user"
        )
        
        # Add to buffer
        self.memory_buffer.append(memory_item)
        
        # Update context window for conversation items
        if memory_type == MemoryType.CONVERSATION:
            self._update_context_window(memory_item)
        
        # Update active context for important items
        if importance >= 0.7:
            self._update_active_context(memory_item)
        
        # Persist to Redis if available
        if self.redis_client:
            self._persist_to_redis()
        
        return memory_item
    
    def get_conversation_history(
        self, 
        limit: int = 20,
        include_metadata: bool = False
    ) -> List[Dict[str, Any]]:
        """Get recent conversation history"""
        
        conversation_items = [
            item for item in self.memory_buffer 
            if item.memory_type == MemoryType.CONVERSATION
        ]
        
        # Sort by timestamp (most recent first)
        conversation_items.sort(key=lambda x: x.timestamp, reverse=True)
        
        # Format for return
        history = []
        for item in conversation_items[:limit]:
            formatted_item = {
                "content": item.content,
                "timestamp": item.timestamp.isoformat(),
                "source": item.source,
                "importance": item.importance
            }
            
            if include_metadata:
                formatted_item["metadata"] = item.metadata
                formatted_item["access_count"] = item.access_count
            
            history.append(formatted_item)
        
        return history
    
    def get_current_context(self) -> Dict[str, Any]:
        """Get current active context"""
        
        context = self.active_context.copy()
        
        # Add recent conversation context
        recent_messages = self.get_conversation_history(limit=5)
        context["recent_conversation"] = recent_messages
        
        # Add task state if available
        task_items = [
            item for item in self.memory_buffer 
            if item.memory_type == MemoryType.TASK_STATE
        ]
        
        if task_items:
            latest_task = max(task_items, key=lambda x: x.timestamp)
            context["current_task"] = latest_task.content
        
        # Add session metadata
        context["session_metadata"] = {
            "session_id": self.session_id,
            "memory_count": len(self.memory_buffer),
            "session_duration": (datetime.now() - self._get_session_start()).total_seconds()
        }
        
        return context
    
    def search_memory(
        self, 
        query: str, 
        memory_types: Optional[List[MemoryType]] = None,
        limit: int = 10
    ) -> List[MemoryItem]:
        """Search memory items by content similarity"""
        
        # Simple text-based search (in production, use semantic search)
        query_lower = query.lower()
        matching_items = []
        
        for item in self.memory_buffer:
            # Filter by memory type if specified
            if memory_types and item.memory_type not in memory_types:
                continue
            
            # Simple text matching
            content_str = str(item.content).lower()
            if query_lower in content_str:
                # Calculate relevance score
                relevance = self._calculate_relevance(query, item)
                matching_items.append((item, relevance))
        
        # Sort by relevance and return top results
        matching_items.sort(key=lambda x: x[1], reverse=True)
        return [item for item, _ in matching_items[:limit]]
    
    def update_importance(self, memory_item: MemoryItem, new_importance: float):
        """Update importance score of a memory item"""
        
        memory_item.importance = new_importance
        memory_item.last_accessed = datetime.now()
        memory_item.access_count += 1
        
        # Update active context if now important
        if new_importance >= 0.7:
            self._update_active_context(memory_item)
        
        if self.redis_client:
            self._persist_to_redis()
    
    def _update_context_window(self, memory_item: MemoryItem):
        """Update context window with conversation items"""
        
        self.context_window.append(memory_item)
        
        # Maintain sliding window size
        max_context_items = 20
        if len(self.context_window) > max_context_items:
            self.context_window = self.context_window[-max_context_items:]
    
    def _update_active_context(self, memory_item: MemoryItem):
        """Update active context with important information"""
        
        context_key = f"{memory_item.memory_type.value}_{memory_item.timestamp.strftime('%H%M%S')}"
        self.active_context[context_key] = {
            "content": memory_item.content,
            "importance": memory_item.importance,
            "timestamp": memory_item.timestamp.isoformat(),
            "type": memory_item.memory_type.value
        }
        
        # Limit active context size
        if len(self.active_context) > 10:
            # Remove least important items
            sorted_items = sorted(
                self.active_context.items(),
                key=lambda x: x[1]["importance"]
            )
            for key, _ in sorted_items[:-10]:
                del self.active_context[key]
    
    def _calculate_relevance(self, query: str, memory_item: MemoryItem) -> float:
        """Calculate relevance score for search results"""
        
        # Simple relevance calculation (can be enhanced with embeddings)
        content_str = str(memory_item.content).lower()
        query_lower = query.lower()
        
        # Exact match bonus
        exact_match = 1.0 if query_lower in content_str else 0.0
        
        # Word overlap
        query_words = set(query_lower.split())
        content_words = set(content_str.split())
        overlap = len(query_words.intersection(content_words)) / len(query_words) if query_words else 0
        
        # Recency bonus
        time_diff = (datetime.now() - memory_item.timestamp).total_seconds()
        recency = max(0, 1 - (time_diff / (24 * 3600)))  # Decay over 24 hours
        
        # Importance factor
        importance = memory_item.importance
        
        # Combined score
        relevance = (exact_match * 0.4) + (overlap * 0.3) + (recency * 0.2) + (importance * 0.1)
        
        return relevance
    
    def _persist_to_redis(self):
        """Persist memory buffer to Redis"""
        
        if not self.redis_client:
            return
        
        try:
            # Serialize memory buffer
            serialized_items = []
            for item in self.memory_buffer:
                serialized_items.append({
                    "content": item.content,
                    "memory_type": item.memory_type.value,
                    "timestamp": item.timestamp.isoformat(),
                    "importance": item.importance,
                    "source": item.source,
                    "metadata": item.metadata,
                    "access_count": item.access_count,
                    "last_accessed": item.last_accessed.isoformat()
                })
            
            # Store in Redis with TTL
            key = f"stm:{self.session_id}"
            self.redis_client.setex(
                key,
                self.ttl_seconds,
                json.dumps({
                    "memory_buffer": serialized_items,
                    "active_context": self.active_context,
                    "session_metadata": {
                        "last_update": datetime.now().isoformat(),
                        "item_count": len(serialized_items)
                    }
                })
            )
            
        except Exception as e:
            print(f"Error persisting STM to Redis: {str(e)}")
    
    def _load_session_data(self):
        """Load existing session data from Redis"""
        
        if not self.redis_client:
            return
        
        try:
            key = f"stm:{self.session_id}"
            data = self.redis_client.get(key)
            
            if data:
                session_data = json.loads(data.decode('utf-8'))
                
                # Restore memory buffer
                for item_data in session_data.get("memory_buffer", []):
                    memory_item = MemoryItem(
                        content=item_data["content"],
                        memory_type=MemoryType(item_data["memory_type"]),
                        timestamp=datetime.fromisoformat(item_data["timestamp"]),
                        importance=item_data["importance"],
                        source=item_data["source"],
                        metadata=item_data["metadata"],
                        access_count=item_data["access_count"],
                        last_accessed=datetime.fromisoformat(item_data["last_accessed"])
                    )
                    self.memory_buffer.append(memory_item)
                
                # Restore active context
                self.active_context = session_data.get("active_context", {})
                
        except Exception as e:
            print(f"Error loading STM from Redis: {str(e)}")
    
    def _get_session_start(self) -> datetime:
        """Get session start time"""
        
        if self.memory_buffer:
            return min(item.timestamp for item in self.memory_buffer)
        return datetime.now()
    
    def clear_session(self):
        """Clear current session memory"""
        
        self.memory_buffer.clear()
        self.context_window.clear()
        self.active_context.clear()
        
        if self.redis_client:
            key = f"stm:{self.session_id}"
            self.redis_client.delete(key)
```

## 🎯 2. Long Term Memory (LTM) System

### **Definition**: Permanent memory storage that persists across sessions and accumulates knowledge over time.

### **LTM Architecture Flow**:
```
Memory Consolidation → Type Classification → Storage Selection → Indexing → Retrieval System
        ↓                     ↓                ↓               ↓            ↓
   STM → LTM           Factual/Episodic    Vector/Graph      Search       Context
   Important Items     /Semantic Types     Databases         Indexes      Assembly
```

### **LTM Implementation**:

#### **Factual Memory System**:
```python
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import sqlite3
from typing import List, Dict, Any, Optional, Tuple

class FactualMemory:
    """Long-term factual memory using semantic embeddings"""
    
    def __init__(
        self,
        db_path: str = "factual_memory.db",
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        self.db_path = db_path
        self.embedding_model = SentenceTransformer(embedding_model)
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize SQLite database for factual memory"""
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS factual_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                content TEXT NOT NULL,
                summary TEXT,
                category TEXT,
                source TEXT,
                confidence REAL DEFAULT 0.8,
                importance REAL DEFAULT 0.5,
                embedding BLOB,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                access_count INTEGER DEFAULT 0,
                last_accessed TIMESTAMP,
                metadata TEXT  -- JSON
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_category ON factual_memories(category);
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_importance ON factual_memories(importance);
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_confidence ON factual_memories(confidence);
        """)
        
        conn.commit()
        conn.close()
    
    def store_fact(
        self,
        content: str,
        summary: Optional[str] = None,
        category: Optional[str] = None,
        source: str = "user",
        confidence: float = 0.8,
        importance: float = 0.5,
        metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        """Store a new fact in long-term memory"""
        
        # Generate embedding
        embedding = self.embedding_model.encode([content])[0]
        embedding_blob = embedding.tobytes()
        
        # Generate summary if not provided
        if not summary:
            summary = self._generate_summary(content)
        
        # Auto-categorize if not provided
        if not category:
            category = self._auto_categorize(content)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO factual_memories 
            (content, summary, category, source, confidence, importance, embedding, metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            content,
            summary,
            category,
            source,
            confidence,
            importance,
            embedding_blob,
            json.dumps(metadata) if metadata else None
        ))
        
        fact_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return fact_id
    
    def retrieve_facts(
        self,
        query: str,
        limit: int = 5,
        min_confidence: float = 0.5,
        categories: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant facts based on semantic similarity"""
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])[0]
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Build query with filters
        sql_query = """
            SELECT id, content, summary, category, source, confidence, importance, 
                   embedding, created_at, access_count, metadata
            FROM factual_memories 
            WHERE confidence >= ?
        """
        params = [min_confidence]
        
        if categories:
            placeholders = ",".join(["?"] * len(categories))
            sql_query += f" AND category IN ({placeholders})"
            params.extend(categories)
        
        cursor.execute(sql_query, params)
        results = cursor.fetchall()
        
        # Calculate similarities
        scored_results = []
        for row in results:
            stored_embedding = np.frombuffer(row[7], dtype=np.float32)
            similarity = cosine_similarity(
                [query_embedding], [stored_embedding]
            )[0][0]
            
            scored_results.append((row, similarity))
        
        # Sort by similarity and return top results
        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        formatted_results = []
        for (row, similarity) in scored_results[:limit]:
            # Update access count
            self._update_access_count(row[0])
            
            formatted_results.append({
                "id": row[0],
                "content": row[1],
                "summary": row[2],
                "category": row[3],
                "source": row[4],
                "confidence": row[5],
                "importance": row[6],
                "similarity": similarity,
                "created_at": row[8],
                "access_count": row[9] + 1,
                "metadata": json.loads(row[10]) if row[10] else {}
            })
        
        conn.close()
        return formatted_results
    
    def update_fact(
        self,
        fact_id: int,
        content: Optional[str] = None,
        confidence: Optional[float] = None,
        importance: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Update an existing fact"""
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        updates = []
        params = []
        
        if content is not None:
            updates.append("content = ?")
            params.append(content)
            
            # Regenerate embedding for new content
            embedding = self.embedding_model.encode([content])[0]
            updates.append("embedding = ?")
            params.append(embedding.tobytes())
        
        if confidence is not None:
            updates.append("confidence = ?")
            params.append(confidence)
        
        if importance is not None:
            updates.append("importance = ?")
            params.append(importance)
        
        if metadata is not None:
            updates.append("metadata = ?")
            params.append(json.dumps(metadata))
        
        if updates:
            updates.append("updated_at = CURRENT_TIMESTAMP")
            params.append(fact_id)
            
            sql_query = f"UPDATE factual_memories SET {', '.join(updates)} WHERE id = ?"
            cursor.execute(sql_query, params)
            
            success = cursor.rowcount > 0
            conn.commit()
            conn.close()
            return success
        
        conn.close()
        return False
    
    def _generate_summary(self, content: str, max_length: int = 100) -> str:
        """Generate a summary of the content"""
        
        # Simple summary generation (in production, use a summarization model)
        sentences = content.split('. ')
        if len(sentences) <= 2:
            return content[:max_length]
        
        # Take first sentence and most important phrases
        summary = sentences[0]
        if len(summary) < max_length - 20:
            # Add key phrases from remaining content
            remaining = '. '.join(sentences[1:])
            words = remaining.split()
            key_words = [word for word in words if len(word) > 5][:5]
            if key_words:
                summary += " Key terms: " + ", ".join(key_words)
        
        return summary[:max_length]
    
    def _auto_categorize(self, content: str) -> str:
        """Auto-categorize content based on keywords"""
        
        content_lower = content.lower()
        
        categories = {
            "personal": ["i ", "my ", "me ", "personal", "family", "friend"],
            "work": ["work", "job", "career", "business", "project", "meeting"],
            "technical": ["code", "programming", "software", "technical", "algorithm"],
            "general": ["fact", "information", "knowledge", "learn"],
            "preference": ["prefer", "like", "dislike", "favorite", "choose"]
        }
        
        for category, keywords in categories.items():
            if any(keyword in content_lower for keyword in keywords):
                return category
        
        return "general"
    
    def _update_access_count(self, fact_id: int):
        """Update access count and last accessed timestamp"""
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            UPDATE factual_memories 
            SET access_count = access_count + 1, last_accessed = CURRENT_TIMESTAMP
            WHERE id = ?
        """, (fact_id,))
        
        conn.commit()
        conn.close()
```

#### **Episodic Memory System**:
```python
from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import sqlite3
import json
from datetime import datetime, timedelta

@dataclass
class Episode:
    """Represents an episodic memory"""
    id: Optional[int]
    title: str
    description: str
    timestamp: datetime
    participants: List[str]
    location: Optional[str]
    context: Dict[str, Any]
    emotions: Dict[str, float]
    importance: float
    tags: List[str]
    summary: str

class EpisodicMemory:
    """Long-term episodic memory for experiences and events"""
    
    def __init__(self, db_path: str = "episodic_memory.db"):
        self.db_path = db_path
        self._initialize_database()
    
    def _initialize_database(self):
        """Initialize database for episodic memories"""
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                summary TEXT,
                timestamp TIMESTAMP NOT NULL,
                participants TEXT,  -- JSON array
                location TEXT,
                context TEXT,       -- JSON object
                emotions TEXT,      -- JSON object
                importance REAL DEFAULT 0.5,
                tags TEXT,          -- JSON array
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_timestamp ON episodes(timestamp);
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_importance ON episodes(importance);
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_location ON episodes(location);
        """)
        
        conn.commit()
        conn.close()
    
    def store_episode(
        self,
        title: str,
        description: str,
        timestamp: Optional[datetime] = None,
        participants: Optional[List[str]] = None,
        location: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
        emotions: Optional[Dict[str, float]] = None,
        importance: float = 0.5,
        tags: Optional[List[str]] = None
    ) -> Episode:
        """Store a new episodic memory"""
        
        if timestamp is None:
            timestamp = datetime.now()
        
        # Generate summary
        summary = self._generate_episode_summary(title, description, participants)
        
        episode = Episode(
            id=None,
            title=title,
            description=description,
            timestamp=timestamp,
            participants=participants or [],
            location=location,
            context=context or {},
            emotions=emotions or {},
            importance=importance,
            tags=tags or [],
            summary=summary
        )
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO episodes 
            (title, description, summary, timestamp, participants, location, 
             context, emotions, importance, tags)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            episode.title,
            episode.description,
            episode.summary,
            episode.timestamp,
            json.dumps(episode.participants),
            episode.location,
            json.dumps(episode.context),
            json.dumps(episode.emotions),
            episode.importance,
            json.dumps(episode.tags)
        ))
        
        episode.id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        return episode
    
    def retrieve_episodes(
        self,
        query: Optional[str] = None,
        time_range: Optional[Tuple[datetime, datetime]] = None,
        participants: Optional[List[str]] = None,
        location: Optional[str] = None,
        tags: Optional[List[str]] = None,
        min_importance: float = 0.0,
        limit: int = 10
    ) -> List[Episode]:
        """Retrieve episodes based on various criteria"""
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        sql_query = "SELECT * FROM episodes WHERE importance >= ?"
        params = [min_importance]
        
        # Add time range filter
        if time_range:
            sql_query += " AND timestamp BETWEEN ? AND ?"
            params.extend([time_range[0], time_range[1]])
        
        # Add location filter
        if location:
            sql_query += " AND location LIKE ?"
            params.append(f"%{location}%")
        
        # Add text search
        if query:
            sql_query += " AND (title LIKE ? OR description LIKE ?)"
            params.extend([f"%{query}%", f"%{query}%"])
        
        sql_query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        
        cursor.execute(sql_query, params)
        results = cursor.fetchall()
        
        episodes = []
        for row in results:
            # Check participant and tag filters
            episode_participants = json.loads(row[5]) if row[5] else []
            episode_tags = json.loads(row[10]) if row[10] else []
            
            if participants and not any(p in episode_participants for p in participants):
                continue
            
            if tags and not any(t in episode_tags for t in tags):
                continue
            
            episode = Episode(
                id=row[0],
                title=row[1],
                description=row[2],
                summary=row[3],
                timestamp=datetime.fromisoformat(row[4]) if isinstance(row[4], str) else row[4],
                participants=episode_participants,
                location=row[6],
                context=json.loads(row[7]) if row[7] else {},
                emotions=json.loads(row[8]) if row[8] else {},
                importance=row[9],
                tags=episode_tags
            )
            episodes.append(episode)
        
        conn.close()
        return episodes
    
    def get_recent_episodes(self, days: int = 7, limit: int = 10) -> List[Episode]:
        """Get recent episodes from the last N days"""
        
        start_date = datetime.now() - timedelta(days=days)
        end_date = datetime.now()
        
        return self.retrieve_episodes(
            time_range=(start_date, end_date),
            limit=limit
        )
    
    def get_episodes_by_pattern(self, pattern_type: str) -> List[Episode]:
        """Get episodes that match certain patterns"""
        
        if pattern_type == "important":
            return self.retrieve_episodes(min_importance=0.8, limit=20)
        elif pattern_type == "emotional":
            # Find episodes with strong emotions
            episodes = self.retrieve_episodes(limit=100)
            emotional_episodes = []
            for episode in episodes:
                if episode.emotions:
                    max_emotion = max(episode.emotions.values()) if episode.emotions.values() else 0
                    if max_emotion > 0.7:
                        emotional_episodes.append(episode)
            return emotional_episodes[:20]
        elif pattern_type == "social":
            # Find episodes with multiple participants
            episodes = self.retrieve_episodes(limit=100)
            return [ep for ep in episodes if len(ep.participants) > 1][:20]
        
        return []
    
    def _generate_episode_summary(
        self, 
        title: str, 
        description: str, 
        participants: Optional[List[str]] = None
    ) -> str:
        """Generate a summary of the episode"""
        
        summary = title
        
        if participants:
            summary += f" with {', '.join(participants)}"
        
        # Add key phrases from description
        if len(description) > 100:
            sentences = description.split('. ')
            if len(sentences) > 1:
                summary += f" - {sentences[0]}"
        else:
            summary += f" - {description}"
        
        return summary[:200]
```

#### **Semantic Memory System**:
```python
import networkx as nx
from typing import Dict, List, Any, Set, Optional, Tuple
import json
import pickle

class Concept:
    """Represents a concept in semantic memory"""
    
    def __init__(
        self, 
        name: str, 
        attributes: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None
    ):
        self.name = name
        self.attributes = attributes or {}
        self.description = description
        self.activation_level = 0.5
        self.creation_time = datetime.now()
        self.last_accessed = datetime.now()
        self.access_count = 0

class SemanticMemory:
    """Graph-based semantic memory for concepts and relationships"""
    
    def __init__(self, storage_path: str = "semantic_memory.pkl"):
        self.graph = nx.Graph()
        self.concepts: Dict[str, Concept] = {}
        self.storage_path = storage_path
        self._load_memory()
    
    def add_concept(
        self, 
        name: str, 
        attributes: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None
    ) -> Concept:
        """Add a new concept to semantic memory"""
        
        if name in self.concepts:
            # Update existing concept
            concept = self.concepts[name]
            if attributes:
                concept.attributes.update(attributes)
            if description:
                concept.description = description
        else:
            # Create new concept
            concept = Concept(name, attributes, description)
            self.concepts[name] = concept
            self.graph.add_node(name, concept=concept)
        
        self._save_memory()
        return concept
    
    def add_relationship(
        self, 
        concept1: str, 
        concept2: str, 
        relationship_type: str,
        strength: float = 1.0,
        properties: Optional[Dict[str, Any]] = None
    ):
        """Add relationship between concepts"""
        
        # Ensure both concepts exist
        if concept1 not in self.concepts:
            self.add_concept(concept1)
        if concept2 not in self.concepts:
            self.add_concept(concept2)
        
        # Add edge with relationship properties
        edge_data = {
            "type": relationship_type,
            "strength": strength,
            "properties": properties or {},
            "created": datetime.now().isoformat()
        }
        
        self.graph.add_edge(concept1, concept2, **edge_data)
        self._save_memory()
    
    def get_related_concepts(
        self, 
        concept_name: str, 
        max_depth: int = 2,
        min_strength: float = 0.3
    ) -> Dict[str, Dict[str, Any]]:
        """Get concepts related to the given concept"""
        
        if concept_name not in self.graph:
            return {}
        
        related = {}
        
        # Use BFS to find related concepts
        visited = set()
        queue = [(concept_name, 0)]
        
        while queue:
            current_concept, depth = queue.pop(0)
            
            if depth >= max_depth or current_concept in visited:
                continue
            
            visited.add(current_concept)
            
            # Get direct neighbors
            for neighbor in self.graph.neighbors(current_concept):
                if neighbor not in visited:
                    edge_data = self.graph.get_edge_data(current_concept, neighbor)
                    
                    if edge_data.get("strength", 1.0) >= min_strength:
                        related[neighbor] = {
                            "relationship": edge_data.get("type", "related"),
                            "strength": edge_data.get("strength", 1.0),
                            "distance": depth + 1,
                            "concept": self.concepts.get(neighbor)
                        }
                        
                        if depth + 1 < max_depth:
                            queue.append((neighbor, depth + 1))
        
        # Update access counts
        if concept_name in self.concepts:
            self.concepts[concept_name].last_accessed = datetime.now()
            self.concepts[concept_name].access_count += 1
        
        return related
    
    def find_path(self, concept1: str, concept2: str) -> Optional[List[str]]:
        """Find conceptual path between two concepts"""
        
        try:
            path = nx.shortest_path(self.graph, concept1, concept2)
            return path
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
    
    def get_concept_clusters(self, min_cluster_size: int = 3) -> List[Set[str]]:
        """Find clusters of related concepts"""
        
        # Use community detection to find concept clusters
        try:
            import networkx.algorithms.community as nx_comm
            communities = nx_comm.greedy_modularity_communities(self.graph)
            return [cluster for cluster in communities if len(cluster) >= min_cluster_size]
        except ImportError:
            # Fallback: simple connected components
            components = list(nx.connected_components(self.graph))
            return [comp for comp in components if len(comp) >= min_cluster_size]
    
    def activate_concept(self, concept_name: str, activation_spread: bool = True):
        """Activate a concept and optionally spread activation to related concepts"""
        
        if concept_name not in self.concepts:
            return
        
        concept = self.concepts[concept_name]
        concept.activation_level = min(1.0, concept.activation_level + 0.3)
        concept.last_accessed = datetime.now()
        concept.access_count += 1
        
        if activation_spread:
            # Spread activation to related concepts
            for neighbor in self.graph.neighbors(concept_name):
                edge_data = self.graph.get_edge_data(concept_name, neighbor)
                strength = edge_data.get("strength", 1.0)
                
                if neighbor in self.concepts:
                    activation_boost = 0.1 * strength
                    self.concepts[neighbor].activation_level = min(
                        1.0, self.concepts[neighbor].activation_level + activation_boost
                    )
    
    def decay_activation(self, decay_rate: float = 0.1):
        """Decay activation levels over time"""
        
        for concept in self.concepts.values():
            concept.activation_level = max(0.0, concept.activation_level - decay_rate)
    
    def get_most_active_concepts(self, limit: int = 10) -> List[Tuple[str, float]]:
        """Get the most active concepts"""
        
        concept_activations = [
            (name, concept.activation_level)
            for name, concept in self.concepts.items()
        ]
        
        concept_activations.sort(key=lambda x: x[1], reverse=True)
        return concept_activations[:limit]
    
    def search_concepts(
        self, 
        query: str, 
        search_type: str = "name"
    ) -> List[Tuple[str, Concept]]:
        """Search for concepts based on various criteria"""
        
        query_lower = query.lower()
        results = []
        
        for name, concept in self.concepts.items():
            match_score = 0
            
            if search_type in ["name", "all"]:
                if query_lower in name.lower():
                    match_score += 1.0
            
            if search_type in ["description", "all"] and concept.description:
                if query_lower in concept.description.lower():
                    match_score += 0.7
            
            if search_type in ["attributes", "all"]:
                for attr_value in concept.attributes.values():
                    if query_lower in str(attr_value).lower():
                        match_score += 0.5
                        break
            
            if match_score > 0:
                results.append((name, concept, match_score))
        
        # Sort by match score
        results.sort(key=lambda x: x[2], reverse=True)
        return [(name, concept) for name, concept, _ in results]
    
    def _save_memory(self):
        """Save semantic memory to disk"""
        
        try:
            memory_data = {
                "graph": self.graph,
                "concepts": self.concepts
            }
            
            with open(self.storage_path, "wb") as f:
                pickle.dump(memory_data, f)
        except Exception as e:
            print(f"Error saving semantic memory: {str(e)}")
    
    def _load_memory(self):
        """Load semantic memory from disk"""
        
        try:
            with open(self.storage_path, "rb") as f:
                memory_data = pickle.load(f)
                self.graph = memory_data.get("graph", nx.Graph())
                self.concepts = memory_data.get("concepts", {})
        except FileNotFoundError:
            # First run, start with empty memory
            pass
        except Exception as e:
            print(f"Error loading semantic memory: {str(e)}")
```

## 🎯 3. Memory Integration and Orchestration

### **Definition**: Integrate all memory systems into a unified memory layer with intelligent coordination.

### **Integration Flow**:
```
User Input → Memory Analysis → Multi-System Query → Context Assembly → Response Enhancement
     ↓            ↓               ↓                  ↓                ↓
Query + STM   Determine        STM + Factual      Combine          Contextual
Context       Relevance        + Episodic         Results          Response
              Types            + Semantic         + Ranking        + Memory Update
```

### **Unified Memory Manager**:

```python
class UnifiedMemoryManager:
    """Orchestrates all memory systems for intelligent memory management"""
    
    def __init__(
        self,
        user_id: str,
        session_id: str,
        redis_client: Optional[redis.Redis] = None
    ):
        self.user_id = user_id
        self.session_id = session_id
        
        # Initialize memory systems
        self.stm = ShortTermMemory(session_id, redis_client=redis_client)
        self.factual_memory = FactualMemory(f"factual_{user_id}.db")
        self.episodic_memory = EpisodicMemory(f"episodic_{user_id}.db")
        self.semantic_memory = SemanticMemory(f"semantic_{user_id}.pkl")
        
        # Memory coordination settings
        self.consolidation_threshold = 0.7
        self.max_context_items = 20
    
    def process_input(
        self, 
        user_input: str, 
        input_type: str = "conversation",
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Process user input and update memory systems"""
        
        # Add to short-term memory
        importance = self._assess_importance(user_input, input_type)
        
        memory_item = self.stm.add_memory(
            content=user_input,
            memory_type=MemoryType.CONVERSATION,
            importance=importance,
            metadata=metadata or {}
        )
        
        # Extract entities and concepts for semantic memory
        entities = self._extract_entities(user_input)
        for entity in entities:
            self.semantic_memory.activate_concept(entity["name"])
            
            # Add new concepts if they don't exist
            if entity["name"] not in self.semantic_memory.concepts:
                self.semantic_memory.add_concept(
                    entity["name"],
                    attributes=entity.get("attributes", {}),
                    description=entity.get("description")
                )
        
        # Check for consolidation to long-term memory
        if importance >= self.consolidation_threshold:
            self._consolidate_to_ltm(memory_item)
        
        # Return current context
        return self.get_comprehensive_context(user_input)
    
    def get_comprehensive_context(
        self, 
        query: str,
        include_history: bool = True
    ) -> Dict[str, Any]:
        """Get comprehensive context from all memory systems"""
        
        context = {
            "query": query,
            "timestamp": datetime.now().isoformat(),
            "session_id": self.session_id,
            "user_id": self.user_id
        }
        
        # Short-term memory context
        if include_history:
            context["conversation_history"] = self.stm.get_conversation_history(limit=10)
            context["current_context"] = self.stm.get_current_context()
        
        # Retrieve relevant facts
        relevant_facts = self.factual_memory.retrieve_facts(query, limit=5)
        context["relevant_facts"] = relevant_facts
        
        # Retrieve relevant episodes
        relevant_episodes = self.episodic_memory.retrieve_episodes(
            query=query, 
            limit=3,
            min_importance=0.6
        )
        context["relevant_episodes"] = [
            {
                "title": ep.title,
                "summary": ep.summary,
                "timestamp": ep.timestamp.isoformat(),
                "importance": ep.importance
            }
            for ep in relevant_episodes
        ]
        
        # Get related concepts
        query_concepts = self._extract_entities(query)
        related_concepts = {}
        for entity in query_concepts[:3]:  # Limit to avoid explosion
            concept_relations = self.semantic_memory.get_related_concepts(
                entity["name"], max_depth=2
            )
            related_concepts[entity["name"]] = concept_relations
        
        context["related_concepts"] = related_concepts
        
        # Get active concepts
        active_concepts = self.semantic_memory.get_most_active_concepts(limit=10)
        context["active_concepts"] = active_concepts
        
        return context
    
    def _assess_importance(self, content: str, input_type: str) -> float:
        """Assess the importance of content for memory consolidation"""
        
        importance = 0.5  # Base importance
        
        # Type-based importance
        type_weights = {
            "conversation": 0.5,
            "task_completion": 0.8,
            "error": 0.7,
            "preference": 0.9,
            "fact": 0.8
        }
        importance = type_weights.get(input_type, 0.5)
        
        # Content-based importance indicators
        importance_indicators = [
            ("important", 0.2),
            ("remember", 0.2),
            ("never", 0.1),
            ("always", 0.1),
            ("prefer", 0.15),
            ("error", 0.1),
            ("problem", 0.1),
            ("success", 0.1),
            ("learned", 0.15)
        ]
        
        content_lower = content.lower()
        for indicator, weight in importance_indicators:
            if indicator in content_lower:
                importance += weight
        
        # Length factor (longer content might be more important)
        if len(content) > 200:
            importance += 0.1
        
        return min(1.0, importance)
    
    def _extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extract entities and concepts from text"""
        
        # Simple entity extraction (in production, use NER models)
        entities = []
        
        # Extract capitalized words as potential entities
        import re
        words = re.findall(r'\b[A-Z][a-zA-Z]+\b', text)
        
        for word in words:
            if len(word) > 2:  # Filter out short words
                entities.append({
                    "name": word.lower(),
                    "type": "entity",
                    "attributes": {"original_form": word}
                })
        
        # Extract quoted phrases as concepts
        quoted_phrases = re.findall(r'"([^"]*)"', text)
        for phrase in quoted_phrases:
            if len(phrase.strip()) > 3:
                entities.append({
                    "name": phrase.strip().lower(),
                    "type": "concept",
                    "description": f"User mentioned: {phrase}"
                })
        
        return entities
    
    def _consolidate_to_ltm(self, memory_item: MemoryItem):
        """Consolidate important short-term memories to long-term storage"""
        
        content = str(memory_item.content)
        
        # Determine consolidation strategy based on content type
        if memory_item.memory_type == MemoryType.CONVERSATION:
            if any(keyword in content.lower() for keyword in ["remember", "fact", "information"]):
                # Store as factual memory
                self.factual_memory.store_fact(
                    content=content,
                    source="conversation",
                    confidence=0.7,
                    importance=memory_item.importance,
                    metadata=memory_item.metadata
                )
            
            # Always create episode for important conversations
            self.episodic_memory.store_episode(
                title=f"Conversation at {memory_item.timestamp.strftime('%H:%M')}",
                description=content,
                timestamp=memory_item.timestamp,
                participants=[self.user_id, "assistant"],
                importance=memory_item.importance,
                context=memory_item.metadata
            )
    
    def search_all_memories(
        self, 
        query: str, 
        memory_types: Optional[List[str]] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Search across all memory systems"""
        
        results = {}
        
        if not memory_types or "stm" in memory_types:
            # Search short-term memory
            stm_results = self.stm.search_memory(query, limit=5)
            results["short_term"] = [
                {
                    "content": item.content,
                    "type": item.memory_type.value,
                    "timestamp": item.timestamp.isoformat(),
                    "importance": item.importance
                }
                for item in stm_results
            ]
        
        if not memory_types or "factual" in memory_types:
            # Search factual memory
            factual_results = self.factual_memory.retrieve_facts(query, limit=5)
            results["factual"] = factual_results
        
        if not memory_types or "episodic" in memory_types:
            # Search episodic memory
            episodic_results = self.episodic_memory.retrieve_episodes(query=query, limit=5)
            results["episodic"] = [
                {
                    "title": ep.title,
                    "description": ep.description,
                    "timestamp": ep.timestamp.isoformat(),
                    "participants": ep.participants,
                    "importance": ep.importance
                }
                for ep in episodic_results
            ]
        
        if not memory_types or "semantic" in memory_types:
            # Search semantic memory
            semantic_results = self.semantic_memory.search_concepts(query)
            results["semantic"] = [
                {
                    "name": name,
                    "description": concept.description,
                    "attributes": concept.attributes,
                    "activation": concept.activation_level
                }
                for name, concept in semantic_results[:5]
            ]
        
        return results
    
    def get_memory_statistics(self) -> Dict[str, Any]:
        """Get comprehensive memory system statistics"""
        
        return {
            "short_term": {
                "items": len(self.stm.memory_buffer),
                "active_context_size": len(self.stm.active_context),
                "session_id": self.session_id
            },
            "factual": {
                "total_facts": len(self.factual_memory._get_all_facts()),
                "categories": self.factual_memory._get_category_counts()
            },
            "episodic": {
                "total_episodes": len(self.episodic_memory._get_all_episodes()),
                "recent_episodes": len(self.episodic_memory.get_recent_episodes())
            },
            "semantic": {
                "total_concepts": len(self.semantic_memory.concepts),
                "total_relationships": self.semantic_memory.graph.number_of_edges(),
                "active_concepts": len([
                    c for c in self.semantic_memory.concepts.values() 
                    if c.activation_level > 0.5
                ])
            }
        }
    
    def cleanup_memories(self, cleanup_config: Optional[Dict[str, Any]] = None):
        """Clean up old and low-importance memories"""
        
        config = cleanup_config or {
            "stm_max_age_hours": 24,
            "factual_min_confidence": 0.3,
            "episodic_min_importance": 0.2,
            "semantic_decay_rate": 0.05
        }
        
        # Clean up short-term memory (handled by TTL in Redis)
        # Factual memory cleanup (remove low-confidence facts)
        # Episodic memory cleanup (archive old, unimportant episodes)
        # Semantic memory activation decay
        self.semantic_memory.decay_activation(config["semantic_decay_rate"])
```

## 🚀 Complete Memory Integration Example

### **End-to-End Usage**:

```python
async def main():
    """Example of complete memory layer usage"""
    
    # Initialize memory manager
    memory_manager = UnifiedMemoryManager(
        user_id="user_123",
        session_id="session_456"
    )
    
    # Simulate conversation with memory
    user_inputs = [
        "I really like machine learning and AI",
        "My favorite programming language is Python",
        "I had a great meeting with John about the project yesterday",
        "Can you remember that I prefer detailed explanations?",
        "What do you know about my preferences?"
    ]
    
    for user_input in user_inputs:
        print(f"\nUser: {user_input}")
        
        # Process input and get context
        context = memory_manager.process_input(user_input)
        
        # Show relevant memories
        print("Relevant context:")
        if context.get("relevant_facts"):
            print(f"  Facts: {len(context['relevant_facts'])} found")
        if context.get("relevant_episodes"):
            print(f"  Episodes: {len(context['relevant_episodes'])} found")
        if context.get("active_concepts"):
            print(f"  Active concepts: {context['active_concepts'][:3]}")
    
    # Search across all memories
    search_results = memory_manager.search_all_memories("Python programming")
    print(f"\nSearch results for 'Python programming': {search_results}")
    
    # Get memory statistics
    stats = memory_manager.get_memory_statistics()
    print(f"\nMemory statistics: {stats}")

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
```

## 🔗 Related Technologies

- **Redis**: High-speed STM storage
- **SQLite**: Persistent LTM storage
- **Sentence Transformers**: Semantic embeddings
- **NetworkX**: Graph-based semantic memory
- **scikit-learn**: Similarity calculations
- **spaCy/NLTK**: Natural language processing

---

*This directory provides a comprehensive memory layer system that enables AI applications to maintain context, learn from interactions, and provide personalized experiences through sophisticated memory management.*