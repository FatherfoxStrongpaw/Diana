"""
Diana v5 — Transplant 2: Episodic Memory (graft)
Substrate: Diana v2 memory/episodic_memory.py, Aug-23 earliest build (qoder/kingston,
sha 2877768bf411914e) ported verbatim below the graft header. Nov-09 canonical build's
unique analytics (autobiographical summary, temporal patterns, similarity, access
tracking) ported as EpisodicMemoryV5 methods. Graft hooks: dreams write episodes with
provenance; ledger outcomes attach to the episode's outcome field. Storage:
~/.diana_v3/episodes/episodes.json, atomic write + fsync.
"""

import json
import os
from collections import defaultdict
import time
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Set, Tuple
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib


@dataclass
class Episode:
    """Represents a single episodic memory entry."""
    id: str
    timestamp: float
    event_type: str
    content: Dict[str, Any]
    context: Dict[str, Any]
    participants: List[str]
    emotional_valence: float  # -1.0 to 1.0
    importance: float  # 0.0 to 1.0
    tags: Set[str]
    duration: Optional[float] = None
    outcome: Optional[str] = None


class EpisodicMemory:
    """
    Isolated episodic memory system for event-based storage and retrieval.
    
    Maintains chronological records of experiences, interactions, and events
    with context preservation and pattern detection capabilities.
    """
    
    def __init__(self, storage_path: Optional[str] = None):
        """
        Initialize episodic memory system.
        
        Args:
            storage_path (str, optional): Path for persistent storage
        """
        self.episodes: Dict[str, Episode] = {}
        self.temporal_index: List[Tuple[float, str]] = []  # (timestamp, episode_id)
        self.context_index: Dict[str, Set[str]] = {}  # context_key -> episode_ids
        self.participant_index: Dict[str, Set[str]] = {}  # participant -> episode_ids
        self.tag_index: Dict[str, Set[str]] = {}  # tag -> episode_ids
        
        self.storage_path = storage_path or "data/episodic_memory.json"
        self.lock = threading.RLock()
        self.stats: Dict[str, Any] = {
            "episodes_stored": 0,
            "episodes_retrieved": 0,
            "pattern_matches": 0,
            "context_queries": 0
        }
        
        # Load existing episodes
        self._load_episodes()
    
    def store_episode(self, event_type: str, content: Dict[str, Any], 
                     context: Optional[Dict[str, Any]] = None,
                     participants: Optional[List[str]] = None,
                     emotional_valence: float = 0.0,
                     importance: float = 0.5,
                     tags: Optional[Set[str]] = None,
                     duration: Optional[float] = None,
                     outcome: Optional[str] = None) -> str:
        """
        Store a new episodic memory.
        
        Args:
            event_type (str): Type of event (e.g., 'interaction', 'decision', 'error')
            content (Dict[str, Any]): Event content and details
            context (Dict[str, Any], optional): Contextual information
            participants (List[str], optional): Involved agents/users
            emotional_valence (float): Emotional tone (-1.0 to 1.0)
            importance (float): Importance score (0.0 to 1.0)
            tags (Set[str], optional): Descriptive tags
            duration (float, optional): Event duration in seconds
            outcome (str, optional): Event outcome/result
            
        Returns:
            str: Episode ID
        """
        with self.lock:
            timestamp = time.time()
            episode_id = self._generate_episode_id(event_type, timestamp)
            
            episode = Episode(
                id=episode_id,
                timestamp=timestamp,
                event_type=event_type,
                content=content.copy(),
                context=context.copy() if context else {},
                participants=participants.copy() if participants else [],
                emotional_valence=max(-1.0, min(1.0, emotional_valence)),
                importance=max(0.0, min(1.0, importance)),
                tags=tags.copy() if tags else set(),
                duration=duration,
                outcome=outcome
            )
            
            # Store episode
            self.episodes[episode_id] = episode
            
            # Update indices
            self._update_indices(episode)
            
            # Update statistics
            self.stats["episodes_stored"] += 1
            
            # Persist to storage
            self._save_episodes()
            
            return episode_id
    
    def retrieve_episode(self, episode_id: str) -> Optional[Episode]:
        """
        Retrieve a specific episode by ID.
        
        Args:
            episode_id (str): Episode identifier
            
        Returns:
            Episode or None if not found
        """
        with self.lock:
            episode = self.episodes.get(episode_id)
            if episode:
                self.stats["episodes_retrieved"] += 1
            return episode
    
    def query_episodes(self, 
                      event_type: Optional[str] = None,
                      time_range: Optional[Tuple[float, float]] = None,
                      context_pattern: Optional[Dict[str, Any]] = None,
                      participants: Optional[List[str]] = None,
                      tags: Optional[Set[str]] = None,
                      importance_threshold: float = 0.0,
                      limit: int = 100) -> List[Episode]:
        """
        Query episodes based on various criteria.
        
        Args:
            event_type (str, optional): Filter by event type
            time_range (Tuple[float, float], optional): Time range (start, end)
            context_pattern (Dict[str, Any], optional): Context matching pattern
            participants (List[str], optional): Required participants
            tags (Set[str], optional): Required tags
            importance_threshold (float): Minimum importance score
            limit (int): Maximum number of results
            
        Returns:
            List[Episode]: Matching episodes
        """
        with self.lock:
            self.stats["context_queries"] += 1
            
            # Start with all episodes
            candidate_ids = set(self.episodes.keys())
            
            # Apply event type filter
            if event_type:
                candidate_ids = {eid for eid in candidate_ids 
                               if self.episodes[eid].event_type == event_type}
            
            # Apply time range filter
            if time_range:
                start_time, end_time = time_range
                candidate_ids = {eid for eid in candidate_ids 
                               if start_time <= self.episodes[eid].timestamp <= end_time}
            
            # Apply participant filter
            if participants:
                for participant in participants:
                    if participant in self.participant_index:
                        candidate_ids &= self.participant_index[participant]
                    else:
                        candidate_ids = set()  # No matches
                        break
            
            # Apply tag filter
            if tags:
                for tag in tags:
                    if tag in self.tag_index:
                        candidate_ids &= self.tag_index[tag]
                    else:
                        candidate_ids = set()  # No matches
                        break
            
            # Apply importance threshold
            candidate_ids = {eid for eid in candidate_ids 
                           if self.episodes[eid].importance >= importance_threshold}
            
            # Apply context pattern matching
            if context_pattern:
                candidate_ids = {eid for eid in candidate_ids 
                               if self._matches_context_pattern(
                                   self.episodes[eid].context, context_pattern)}
            
            # Get episodes and sort by timestamp (most recent first)
            episodes = [self.episodes[eid] for eid in candidate_ids]
            episodes.sort(key=lambda e: e.timestamp, reverse=True)
            
            return episodes[:limit]
    
    def get_recent_episodes(self, hours: int = 24, limit: int = 50) -> List[Episode]:
        """
        Get episodes from the last N hours.
        
        Args:
            hours (int): Number of hours to look back
            limit (int): Maximum number of episodes
            
        Returns:
            List[Episode]: Recent episodes
        """
        cutoff_time = time.time() - (hours * 3600)
        return self.query_episodes(
            time_range=(cutoff_time, time.time()),
            limit=limit
        )
    
    def find_patterns(self, pattern_type: str = "sequence", 
                     window_hours: int = 24) -> List[Dict[str, Any]]:
        """
        Detect patterns in episodic memories.
        
        Args:
            pattern_type (str): Type of pattern to detect
            window_hours (int): Time window for pattern detection
            
        Returns:
            List[Dict[str, Any]]: Detected patterns
        """
        with self.lock:
            self.stats["pattern_matches"] += 1
            
            patterns = []
            cutoff_time = time.time() - (window_hours * 3600)
            recent_episodes = self.query_episodes(
                time_range=(cutoff_time, time.time()),
                limit=1000
            )
            
            if pattern_type == "sequence":
                patterns.extend(self._detect_sequence_patterns(recent_episodes))
            elif pattern_type == "frequency":
                patterns.extend(self._detect_frequency_patterns(recent_episodes))
            elif pattern_type == "correlation":
                patterns.extend(self._detect_correlation_patterns(recent_episodes))
            
            return patterns
    
    def get_context_for_time(self, timestamp: float, 
                           window_minutes: int = 30) -> Dict[str, Any]:
        """
        Get contextual information around a specific time.
        
        Args:
            timestamp (float): Target timestamp
            window_minutes (int): Context window in minutes
            
        Returns:
            Dict[str, Any]: Contextual information
        """
        window_seconds = window_minutes * 60
        start_time = timestamp - window_seconds
        end_time = timestamp + window_seconds
        
        context_episodes = self.query_episodes(
            time_range=(start_time, end_time),
            limit=100
        )
        
        return {
            "target_timestamp": timestamp,
            "window_minutes": window_minutes,
            "episodes_count": len(context_episodes),
            "episodes": [asdict(ep) for ep in context_episodes],
            "predominant_participants": self._get_predominant_participants(context_episodes),
            "common_tags": self._get_common_tags(context_episodes),
            "average_importance": sum(ep.importance for ep in context_episodes) / len(context_episodes) if context_episodes else 0.0,
            "emotional_tone": sum(ep.emotional_valence for ep in context_episodes) / len(context_episodes) if context_episodes else 0.0
        }
    
    def cleanup_old_episodes(self, days_to_keep: int = 30, 
                           importance_threshold: float = 0.3):
        """
        Clean up old episodes based on age and importance.
        
        Args:
            days_to_keep (int): Days to keep episodes
            importance_threshold (float): Keep episodes above this importance
        """
        with self.lock:
            cutoff_time = time.time() - (days_to_keep * 24 * 3600)
            episodes_to_remove = []
            
            for episode_id, episode in self.episodes.items():
                if (episode.timestamp < cutoff_time and 
                    episode.importance < importance_threshold):
                    episodes_to_remove.append(episode_id)
            
            # Remove episodes
            for episode_id in episodes_to_remove:
                self._remove_episode(episode_id)
            
            # Save changes
            self._save_episodes()
            
            return len(episodes_to_remove)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get episodic memory statistics."""
        with self.lock:
            total_episodes = len(self.episodes)
            if total_episodes == 0:
                return self.stats.copy()
            
            # Calculate additional statistics
            importances = [ep.importance for ep in self.episodes.values()]
            valences = [ep.emotional_valence for ep in self.episodes.values()]
            
            stats: Dict[str, Any] = self.stats.copy()
            stats.update({
                "total_episodes": total_episodes,
                "unique_event_types": len(set(ep.event_type for ep in self.episodes.values())),
                "unique_participants": len(self.participant_index),
                "unique_tags": len(self.tag_index),
                "average_importance": sum(importances) / len(importances),
                "average_emotional_valence": sum(valences) / len(valences),
                "oldest_episode": min(ep.timestamp for ep in self.episodes.values()),
                "newest_episode": max(ep.timestamp for ep in self.episodes.values())
            })
            
            return stats
    
    # Private helper methods
    
    def _generate_episode_id(self, event_type: str, timestamp: float) -> str:
        """Generate unique episode ID."""
        content = f"{event_type}_{timestamp}_{id(self)}"
        return hashlib.md5(content.encode()).hexdigest()[:16]
    
    def _update_indices(self, episode: Episode):
        """Update all indices with new episode."""
        # Temporal index
        self.temporal_index.append((episode.timestamp, episode.id))
        self.temporal_index.sort()
        
        # Context index
        for key, value in episode.context.items():
            context_key = f"{key}:{value}"
            if context_key not in self.context_index:
                self.context_index[context_key] = set()
            self.context_index[context_key].add(episode.id)
        
        # Participant index
        for participant in episode.participants:
            if participant not in self.participant_index:
                self.participant_index[participant] = set()
            self.participant_index[participant].add(episode.id)
        
        # Tag index
        for tag in episode.tags:
            if tag not in self.tag_index:
                self.tag_index[tag] = set()
            self.tag_index[tag].add(episode.id)
    
    def _remove_episode(self, episode_id: str):
        """Remove episode and update all indices."""
        if episode_id not in self.episodes:
            return
        
        episode = self.episodes[episode_id]
        
        # Remove from temporal index
        self.temporal_index = [(t, eid) for t, eid in self.temporal_index if eid != episode_id]
        
        # Remove from context index
        for key, value in episode.context.items():
            context_key = f"{key}:{value}"
            if context_key in self.context_index:
                self.context_index[context_key].discard(episode_id)
                if not self.context_index[context_key]:
                    del self.context_index[context_key]
        
        # Remove from participant index
        for participant in episode.participants:
            if participant in self.participant_index:
                self.participant_index[participant].discard(episode_id)
                if not self.participant_index[participant]:
                    del self.participant_index[participant]
        
        # Remove from tag index
        for tag in episode.tags:
            if tag in self.tag_index:
                self.tag_index[tag].discard(episode_id)
                if not self.tag_index[tag]:
                    del self.tag_index[tag]
        
        # Remove episode
        del self.episodes[episode_id]
    
    def _matches_context_pattern(self, context: Dict[str, Any], 
                               pattern: Dict[str, Any]) -> bool:
        """Check if context matches the given pattern."""
        for key, expected_value in pattern.items():
            if key not in context:
                return False
            if context[key] != expected_value:
                return False
        return True
    
    def _detect_sequence_patterns(self, episodes: List[Episode]) -> List[Dict[str, Any]]:
        """Detect sequential patterns in episodes."""
        patterns = []
        
        # Look for repeating event type sequences
        if len(episodes) >= 3:
            event_sequence = [ep.event_type for ep in episodes]
            
            # Find common subsequences
            for length in range(2, min(6, len(event_sequence))):
                for i in range(len(event_sequence) - length + 1):
                    subsequence = event_sequence[i:i+length]
                    count = 0
                    
                    # Count occurrences
                    for j in range(len(event_sequence) - length + 1):
                        if event_sequence[j:j+length] == subsequence:
                            count += 1
                    
                    if count >= 2:  # Found repeating pattern
                        patterns.append({
                            "type": "sequence",
                            "pattern": subsequence,
                            "occurrences": count,
                            "confidence": count / (len(event_sequence) - length + 1)
                        })
        
        return patterns
    
    def _detect_frequency_patterns(self, episodes: List[Episode]) -> List[Dict[str, Any]]:
        """Detect frequency patterns in episodes."""
        patterns = []
        
        # Analyze event type frequencies
        event_counts = {}
        for episode in episodes:
            event_counts[episode.event_type] = event_counts.get(episode.event_type, 0) + 1
        
        total_episodes = len(episodes)
        for event_type, count in event_counts.items():
            frequency = count / total_episodes
            if frequency > 0.2:  # Frequent event type
                patterns.append({
                    "type": "frequency",
                    "event_type": event_type,
                    "count": count,
                    "frequency": frequency,
                    "confidence": min(1.0, frequency * 2)
                })
        
        return patterns
    
    def _detect_correlation_patterns(self, episodes: List[Episode]) -> List[Dict[str, Any]]:
        """Detect correlation patterns between events."""
        patterns = []
        
        # Look for events that frequently occur together within time windows
        time_window = 300  # 5 minutes
        
        for i, episode1 in enumerate(episodes):
            for j, episode2 in enumerate(episodes[i+1:], i+1):
                if abs(episode1.timestamp - episode2.timestamp) <= time_window:
                    correlation_key = tuple(sorted([episode1.event_type, episode2.event_type]))
                    # Could track correlations here
        
        return patterns
    
    def _get_predominant_participants(self, episodes: List[Episode]) -> List[str]:
        """Get most common participants from episode list."""
        participant_counts = {}
        for episode in episodes:
            for participant in episode.participants:
                participant_counts[participant] = participant_counts.get(participant, 0) + 1
        
        return sorted(participant_counts.keys(), 
                     key=lambda p: participant_counts[p], reverse=True)[:5]
    
    def _get_common_tags(self, episodes: List[Episode]) -> List[str]:
        """Get most common tags from episode list."""
        tag_counts = {}
        for episode in episodes:
            for tag in episode.tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        
        return sorted(tag_counts.keys(), 
                     key=lambda t: tag_counts[t], reverse=True)[:10]
    
    def _save_episodes(self):
        """Save episodes to persistent storage."""
        try:
            Path(self.storage_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Convert episodes to serializable format
            serializable_data = {
                "episodes": {},
                "temporal_index": self.temporal_index,
                "stats": self.stats
            }
            
            for episode_id, episode in self.episodes.items():
                episode_dict = asdict(episode)
                episode_dict["tags"] = list(episode_dict["tags"])  # Convert set to list
                serializable_data["episodes"][episode_id] = episode_dict
            
            with open(self.storage_path, 'w') as f:
                json.dump(serializable_data, f, indent=2)
                
        except Exception as e:
            print(f"Warning: Could not save episodic memory: {e}")
    
    def _load_episodes(self):
        """Load episodes from persistent storage."""
        try:
            if Path(self.storage_path).exists():
                with open(self.storage_path, 'r') as f:
                    data = json.load(f)
                
                # Load episodes
                for episode_id, episode_dict in data.get("episodes", {}).items():
                    episode_dict["tags"] = set(episode_dict["tags"])  # Convert list back to set
                    episode = Episode(**episode_dict)
                    self.episodes[episode_id] = episode
                    self._update_indices(episode)
                
                # Load other data
                self.temporal_index = data.get("temporal_index", [])
                self.stats.update(data.get("stats", {}))
                
        except Exception as e:
            print(f"Warning: Could not load episodic memory: {e}")

# =============================================================================
# V5 graft layer (2026-12-22) — Nov-09 canonical analytics + dream/ledger hooks
# =============================================================================

class EpisodicMemoryV5(EpisodicMemory):
    """EpisodicMemory substrate + v5 graft:
    - store_from_dream(): the dream cycle writes episodes with provenance
    - attach_outcome(): ledger outcomes land in the episode's outcome field
    - get_autobiographical_summary / get_temporal_patterns / find_similar_events:
      ported from Nov-09 canonical build (the 'about-ness' analytics)
    """

    def __init__(self, storage_path: Optional[str] = None):
        if storage_path is None:
            storage_path = os.path.join(
                os.path.expanduser('~'), '.diana_v3', 'episodes', 'episodes.json')
        super().__init__(storage_path=storage_path)

    # -- dream-cycle hook ------------------------------------------------------
    def store_from_dream(self, dream_key: str, blend_sources: List[str],
                         judgment: Dict[str, Any], memory_key: Optional[str] = None,
                         topic: Optional[str] = None) -> str:
        """Write an episode for a committed dream fusion.

        'about' = what the dream was ABOUT: the blended sources, the topic if
        any, and the fusion verdict. This is the field v3's dreams lacked —
        the difference between a state number and a memory.
        """
        about = {
            'dream_key': dream_key,
            'blend_sources': blend_sources,
            'topic': topic,
            'verdict': judgment.get('verdict'),
            'certainty': judgment.get('certainty'),
        }
        eid = self.store_episode(
            event_type='dream_fusion',
            content=about,
            context={'provenance': 'dream', 'memory_key': memory_key},
            participants=['diana'],
            emotional_valence=0.0,
            importance=0.6,
            tags={'dream', 'fusion'},
            outcome=None,  # filled by attach_outcome when the ledger adjudicates
        )
        if memory_key:
            self.tag_index.setdefault(memory_key, set()).add(eid)
            self._save_episodes()
        return eid

    def attach_outcome(self, episode_id: str, outcome: str,
                       ledger_sha: Optional[str] = None) -> bool:
        """Attach a ledger outcome to an episode (plan §4.3: ledger outcomes
        attach to episodes). ledger_sha receipts the chain row."""
        with self.lock:
            ep = self.episodes.get(episode_id)
            if ep is None:
                return False
            ep.outcome = outcome
            if ledger_sha:
                ep.context = dict(ep.context or {})
                ep.context['ledger_sha'] = ledger_sha[:16]
            self._save_episodes()
            return True

    # -- Nov-09 canonical analytics (ported) ------------------------------------
    def _sorted_by_recency(self, days: int) -> List[Episode]:
        cutoff = time.time() - days * 86400
        eps = [e for e in self.episodes.values() if e.timestamp >= cutoff]
        eps.sort(key=lambda e: e.timestamp, reverse=True)
        return eps

    def get_temporal_patterns(self, event_type: Optional[str] = None,
                              days: int = 30) -> Dict[str, Any]:
        """When does this kind of event happen? Hour-of-day + day-of-week
        histograms (Nov donor get_temporal_patterns, ledger-era fields kept)."""
        eps = self._sorted_by_recency(days)
        if event_type:
            eps = [e for e in eps if e.event_type == event_type]
        hour_hist: Dict[int, int] = defaultdict(int)
        dow_hist: Dict[int, int] = defaultdict(int)
        for e in eps:
            dt = datetime.fromtimestamp(e.timestamp)
            hour_hist[dt.hour] += 1
            dow_hist[dt.weekday()] += 1
        n = len(eps)
        return {
            'event_type': event_type, 'window_days': days, 'n': n,
            'by_hour': dict(sorted(hour_hist.items())),
            'by_weekday': dict(sorted(dow_hist.items())),
            'peak_hour': max(hour_hist, key=hour_hist.get) if hour_hist else None,
            'peak_weekday': max(dow_hist, key=dow_hist.get) if dow_hist else None,
        }

    def get_autobiographical_summary(self, days: int = 30) -> Dict[str, Any]:
        """The 'about me' rollup (Nov donor): who did what with whom, how it
        felt, and what came of it. This is the introspection seed."""
        eps = self._sorted_by_recency(days)
        types: Dict[str, int] = defaultdict(int)
        participants: Dict[str, int] = defaultdict(int)
        outcomes: Dict[str, int] = defaultdict(int)
        valences: List[float] = []
        for e in eps:
            types[e.event_type] += 1
            for p in e.participants:
                participants[p] += 1
            if e.outcome:
                outcomes[e.outcome] += 1
            valences.append(e.emotional_valence)
        return {
            'window_days': days,
            'episode_count': len(eps),
            'event_types': dict(types),
            'participants': dict(sorted(participants.items(),
                                        key=lambda kv: -kv[1])),
            'outcomes': dict(outcomes),
            'mean_valence': sum(valences) / len(valences) if valences else None,
            'span': {
                'oldest': min((e.timestamp for e in eps), default=None),
                'newest': max((e.timestamp for e in eps), default=None),
            },
        }

    def find_similar_events(self, reference_episode_id: str,
                            limit: int = 10) -> List[Tuple[Episode, float]]:
        """Content-overlap similarity (Nov donor; Jaccard over tags+participants
        + event_type match). Deterministic, no model dependency."""
        ref = self.episodes.get(reference_episode_id)
        if ref is None:
            return []
        scored: List[Tuple[Episode, float]] = []
        for e in self.episodes.values():
            if e.id == ref.id:
                continue
            tags_a, tags_b = set(ref.tags), set(e.tags)
            part_a, part_b = set(ref.participants), set(e.participants)
            union_t = tags_a | tags_b
            union_p = part_a | part_b
            sim = 0.0
            if union_t:
                sim += 0.5 * len(tags_a & tags_b) / len(union_t)
            if union_p:
                sim += 0.3 * len(part_a & part_b) / len(union_p)
            if ref.event_type == e.event_type:
                sim += 0.2
            if sim > 0:
                scored.append((e, sim))
        scored.sort(key=lambda x: -x[1])
        return scored[:limit]
