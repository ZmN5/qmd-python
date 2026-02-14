"""QMD Python - LLM Session Manager

Provides reference-counted LLM session management with:
- Automatic idle timeout (default 5 minutes)
- Touch activity mechanism for keep-alive
- Memory-efficient model loading/unloading
"""

import asyncio
import time
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Callable, Dict, List, Optional, Set


@dataclass
class SessionInfo:
    """Information about an LLM session"""
    session_id: str
    model_name: str
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    ref_count: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def idle_time(self) -> float:
        """Time since last activity in seconds"""
        return time.time() - self.last_activity
    
    @property
    def age(self) -> float:
        """Session age in seconds"""
        return time.time() - self.created_at


class LLMSessionManager:
    """
    Manages LLM model sessions with reference counting and idle timeout.
    
    Features:
    - Reference counting for shared model usage
    - Automatic idle timeout (default 5 minutes)
    - Touch activity mechanism for keep-alive
    - Async cleanup of idle sessions
    
    Example:
        manager = LLMSessionManager(idle_timeout_minutes=5)
        
        # Acquire session
        session = manager.acquire_session("my_session", "Qwen/Qwen3-1.7B")
        
        # Use model...
        
        # Touch activity to keep alive
        manager.touch_activity("my_session")
        
        # Release session
        manager.release_session("my_session")
    """
    
    DEFAULT_IDLE_TIMEOUT_MINUTES = 5
    DEFAULT_CLEANUP_INTERVAL_SECONDS = 60
    
    def __init__(
        self,
        idle_timeout_minutes: float = DEFAULT_IDLE_TIMEOUT_MINUTES,
        cleanup_interval_seconds: float = DEFAULT_CLEANUP_INTERVAL_SECONDS,
        on_load: Optional[Callable[[str], Any]] = None,
        on_unload: Optional[Callable[[str], Any]] = None,
    ):
        """
        Initialize LLM Session Manager.
        
        Args:
            idle_timeout_minutes: Idle timeout before automatic unload
            cleanup_interval_seconds: How often to check for idle sessions
            on_load: Callback when model is loaded (receives model_name)
            on_unload: Callback when model is unloaded (receives model_name)
        """
        self.idle_timeout_seconds = idle_timeout_minutes * 60
        self.cleanup_interval_seconds = cleanup_interval_seconds
        self.on_load = on_load
        self.on_unload = on_unload
        
        # Session storage
        self._sessions: Dict[str, SessionInfo] = {}
        self._models: Dict[str, Any] = {}  # model_name -> model instance
        self._model_ref_count: Dict[str, int] = {}  # model_name -> total refs
        
        # Thread safety
        self._lock = Lock()
        
        # Cleanup task
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running = False
    
    def acquire_session(
        self, 
        session_id: str, 
        model_name: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> SessionInfo:
        """
        Acquire or create a session.
        
        If session exists, increments reference count.
        If model not loaded, triggers load callback.
        
        Args:
            session_id: Unique session identifier
            model_name: Model to use for this session
            metadata: Optional metadata to store with session
            
        Returns:
            SessionInfo object
        """
        with self._lock:
            if session_id in self._sessions:
                # Existing session - increment ref count
                session = self._sessions[session_id]
                session.ref_count += 1
                session.last_activity = time.time()
                if metadata:
                    session.metadata.update(metadata)
                return session
            
            # New session
            session = SessionInfo(
                session_id=session_id,
                model_name=model_name,
                metadata=metadata or {}
            )
            self._sessions[session_id] = session
            
            # Increment model ref count
            if model_name not in self._model_ref_count:
                self._model_ref_count[model_name] = 0
                # First use of this model - trigger load
                if self.on_load:
                    self._models[model_name] = self.on_load(model_name)
            
            self._model_ref_count[model_name] += 1
            
            return session
    
    def release_session(self, session_id: str) -> bool:
        """
        Release a session (decrement reference count).
        
        When ref count reaches 0, session becomes eligible for cleanup
        but is not immediately removed (waits for idle timeout).
        
        Args:
            session_id: Session to release
            
        Returns:
            True if session was found and released
        """
        with self._lock:
            if session_id not in self._sessions:
                return False
            
            session = self._sessions[session_id]
            session.ref_count = max(0, session.ref_count - 1)
            session.last_activity = time.time()
            
            # Decrement model ref count
            model_name = session.model_name
            if model_name in self._model_ref_count:
                self._model_ref_count[model_name] = max(
                    0, self._model_ref_count[model_name] - 1
                )
            
            return True
    
    def touch_activity(self, session_id: str) -> bool:
        """
        Update last activity time for a session (keep-alive).
        
        Args:
            session_id: Session to touch
            
        Returns:
            True if session exists and was updated
        """
        with self._lock:
            if session_id not in self._sessions:
                return False
            
            self._sessions[session_id].last_activity = time.time()
            return True
    
    def get_session(self, session_id: str) -> Optional[SessionInfo]:
        """Get session info by ID"""
        with self._lock:
            return self._sessions.get(session_id)
    
    def get_model(self, model_name: str) -> Optional[Any]:
        """Get loaded model instance"""
        with self._lock:
            return self._models.get(model_name)
    
    def list_sessions(self) -> List[SessionInfo]:
        """List all active sessions"""
        with self._lock:
            return list(self._sessions.values())
    
    def list_models(self) -> List[str]:
        """List all loaded model names"""
        with self._lock:
            return list(self._models.keys())
    
    def get_stats(self) -> Dict[str, Any]:
        """Get session manager statistics"""
        with self._lock:
            return {
                "total_sessions": len(self._sessions),
                "loaded_models": len(self._models),
                "sessions_by_model": dict(self._model_ref_count),
                "session_details": [
                    {
                        "id": s.session_id,
                        "model": s.model_name,
                        "ref_count": s.ref_count,
                        "idle_time": s.idle_time,
                        "age": s.age
                    }
                    for s in self._sessions.values()
                ]
            }
    
    def is_model_loaded(self, model_name: str) -> bool:
        """Check if a model is currently loaded"""
        with self._lock:
            return model_name in self._models
    
    def force_unload_model(self, model_name: str) -> bool:
        """
        Force unload a model regardless of reference count.
        
        WARNING: This may cause errors in active sessions using this model.
        
        Args:
            model_name: Model to unload
            
        Returns:
            True if model was unloaded
        """
        with self._lock:
            if model_name not in self._models:
                return False
            
            # Remove sessions using this model
            sessions_to_remove = [
                sid for sid, s in self._sessions.items()
                if s.model_name == model_name
            ]
            for sid in sessions_to_remove:
                del self._sessions[sid]
            
            # Unload model
            if self.on_unload:
                self.on_unload(model_name)
            
            del self._models[model_name]
            if model_name in self._model_ref_count:
                del self._model_ref_count[model_name]
            
            return True
    
    def _cleanup_idle_sessions(self) -> List[str]:
        """
        Clean up idle sessions with zero reference count.
        
        Returns:
            List of removed session IDs
        """
        removed = []
        models_to_check: Set[str] = set()
        
        with self._lock:
            now = time.time()
            sessions_to_remove = []
            
            for session_id, session in self._sessions.items():
                # Remove if idle timeout exceeded and ref count is 0
                if session.ref_count == 0 and session.idle_time > self.idle_timeout_seconds:
                    sessions_to_remove.append(session_id)
                    models_to_check.add(session.model_name)
            
            for session_id in sessions_to_remove:
                del self._sessions[session_id]
                removed.append(session_id)
            
            # Check models for unloading
            for model_name in models_to_check:
                # Recalculate total ref count
                total_refs = sum(
                    s.ref_count for s in self._sessions.values()
                    if s.model_name == model_name
                )
                self._model_ref_count[model_name] = total_refs
                
                # Unload if no references
                if total_refs == 0 and model_name in self._models:
                    if self.on_unload:
                        self.on_unload(model_name)
                    del self._models[model_name]
                    del self._model_ref_count[model_name]
        
        return removed
    
    async def start_cleanup_task(self):
        """Start background cleanup task"""
        self._running = True
        while self._running:
            await asyncio.sleep(self.cleanup_interval_seconds)
            if not self._running:
                break
            removed = self._cleanup_idle_sessions()
            if removed:
                print(f"Cleaned up {len(removed)} idle sessions")
    
    def start(self):
        """Start the session manager with background cleanup"""
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self.start_cleanup_task())
    
    def stop(self):
        """Stop the session manager and cleanup task"""
        self._running = False
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
    
    async def close(self):
        """Close all sessions and unload all models"""
        self.stop()
        
        with self._lock:
            # Unload all models
            for model_name in list(self._models.keys()):
                if self.on_unload:
                    self.on_unload(model_name)
            
            self._sessions.clear()
            self._models.clear()
            self._model_ref_count.clear()


class ManagedLLMClient:
    """
    High-level client that uses LLMSessionManager for automatic lifecycle management.
    
    Example:
        client = ManagedLLMClient(
            model_name="Qwen/Qwen3-1.7B",
            load_fn=lambda m: AutoModel.from_pretrained(m),
            unload_fn=lambda m, model: None  # Optional cleanup
        )
        
        async with client.session() as llm:
            result = llm.generate("Hello")
    """
    
    def __init__(
        self,
        model_name: str,
        load_fn: Callable[[str], Any],
        unload_fn: Optional[Callable[[str, Any], None]] = None,
        idle_timeout_minutes: float = 5
    ):
        """
        Initialize managed LLM client.
        
        Args:
            model_name: Model identifier
            load_fn: Function to load model (receives model_name, returns model)
            unload_fn: Optional function to unload model (receives model_name, model)
            idle_timeout_minutes: Idle timeout
        """
        self.model_name = model_name
        self._load_fn = load_fn
        self._unload_fn = unload_fn
        
        def on_load(name: str) -> Any:
            return self._load_fn(name)
        
        def on_unload(name: str):
            if self._unload_fn:
                model = self._manager.get_model(name)
                if model:
                    self._unload_fn(name, model)
        
        self._manager = LLMSessionManager(
            idle_timeout_minutes=idle_timeout_minutes,
            on_load=on_load,
            on_unload=on_unload
        )
        
        self._session_counter = 0
    
    def _generate_session_id(self) -> str:
        """Generate unique session ID"""
        self._session_counter += 1
        return f"{self.model_name}_{self._session_counter}_{time.time()}"
    
    def get_model(self) -> Optional[Any]:
        """Get the loaded model (if any)"""
        return self._manager.get_model(self.model_name)
    
    def ensure_loaded(self) -> Any:
        """
        Ensure model is loaded, return model instance.
        Creates a background session to keep model alive.
        """
        session_id = f"_background_{self.model_name}"
        self._manager.acquire_session(session_id, self.model_name)
        return self._manager.get_model(self.model_name)
    
    def release_background(self):
        """Release the background session"""
        session_id = f"_background_{self.model_name}"
        self._manager.release_session(session_id)
    
    def touch(self):
        """Touch all sessions for this model to keep alive"""
        for session in self._manager.list_sessions():
            if session.model_name == self.model_name:
                self._manager.touch_activity(session.session_id)
    
    class SessionContext:
        """Async context manager for LLM sessions"""
        
        def __init__(self, client: 'ManagedLLMClient', session_id: str):
            self.client = client
            self.session_id = session_id
            self.model = None
        
        async def __aenter__(self):
            session = self.client._manager.acquire_session(
                self.session_id, self.client.model_name
            )
            self.model = self.client._manager.get_model(session.model_name)
            return self.model
        
        async def __aexit__(self, exc_type, exc_val, exc_tb):
            self.client._manager.release_session(self.session_id)
    
    def session(self) -> 'ManagedLLMClient.SessionContext':
        """Get a session context manager"""
        return self.SessionContext(self, self._generate_session_id())
    
    async def start(self):
        """Start background cleanup"""
        self._manager.start()
    
    async def close(self):
        """Close and cleanup"""
        await self._manager.close()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get client statistics"""
        return self._manager.get_stats()


def create_transformers_manager(
    model_name: str = "Qwen/Qwen3-1.7B",
    device: Optional[str] = None,
    idle_timeout_minutes: float = 5
) -> ManagedLLMClient:
    """
    Create a managed LLM client for transformers models.
    
    Args:
        model_name: HuggingFace model name
        device: Device to load model on
        idle_timeout_minutes: Idle timeout
        
    Returns:
        Configured ManagedLLMClient
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    # Auto-detect device
    if device is None:
        try:
            import torch
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        except ImportError:
            device = "cpu"
    
    final_device = device  # Capture for closure
    tokenizer_cache = {}
    model_cache = {}
    
    def load_fn(name: str):
        if name in model_cache:
            return {"model": model_cache[name], "tokenizer": tokenizer_cache[name]}
        
        tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        tokenizer_cache[name] = tokenizer
        
        load_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": "auto",
        }
        if final_device == "cuda":
            load_kwargs["device_map"] = "auto"
        
        model = AutoModelForCausalLM.from_pretrained(name, **load_kwargs)
        if final_device != "cuda":
            model = model.to(final_device)
        model.eval()
        
        model_cache[name] = model
        
        return {"model": model, "tokenizer": tokenizer, "device": final_device}
    
    def unload_fn(name: str, model_dict: dict):
        if name in model_cache:
            del model_cache[name]
        if name in tokenizer_cache:
            del tokenizer_cache[name]
        import torch
        torch.cuda.empty_cache()
    
    return ManagedLLMClient(
        model_name=model_name,
        load_fn=load_fn,
        unload_fn=unload_fn,
        idle_timeout_minutes=idle_timeout_minutes
    )
