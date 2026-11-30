# Yellow Phoenix — Port Module 5: consensus.py

Read these files:
~/Desktop/Phoenix All Folders/03_Yellow_Phoenix_46GB_Reference/core/consensus.py
~/Desktop/Phoenix All Folders/03_Yellow_Phoenix_46GB_Reference/core/multi_vm_consensus.py

Create a clean rewrite at:
~/yellow_phoenix/python/core/consensus.py

Create tests at:
~/yellow_phoenix/tests/test_consensus.py

## RULES
- NO imports from phoenix_, red_phoenix, alfred_, crystal_, or any old tree namespace
- NO biological metaphors (no "cell", "organism", "immune", "healing", "trauma", "DNA")
- Use geometric/physical/systems language: weighted voting, geometric confidence, lattice agreement, fault tolerance boundary
- NO hardcoded paths — use relative paths or configurable paths
- NO global state — pass dependencies as arguments
- Use Python type hints
- Add docstrings

## CORE LOGIC
- Weighted voting consensus across multiple agents/VMs
- BFT-style fault tolerance: tolerate up to f faulty nodes out of 3f+1 total
- Geometric confidence scoring: weight votes by the confidence score of each voter
- Two modes:
  1. Single-vm consensus: weighted vote among local agents
  2. Multi-vm consensus: distributed vote across VM boundaries with message passing

## EXPECTED STRUCTURE

class Vote:
    """A single vote in the geometric consensus lattice."""
    voter_id: str
    proposal_id: str
    decision: bool
    confidence: float  # geometric confidence score (0.0 to 1.0)

class ConsensusResult:
    """The aggregated result of a consensus round."""
    proposal_id: str
    approved: bool
    total_weight: float
    voter_count: int
    confidence: float

class ConsensusEngine:
    """A geometric consensus lattice that aggregates weighted votes
    across multiple nodes to reach fault-tolerant agreement."""
    
    def __init__(self, node_id: str, total_nodes: int, fault_tolerance: int):
        ...
    
    def cast_vote(self, proposal_id: str, decision: bool, confidence: float) -> Vote:
        """Create a weighted vote coordinate in the consensus lattice."""
        ...
    
    def collect_votes(self, proposal_id: str, votes: list[Vote]) -> ConsensusResult:
        """Aggregate votes and determine if the proposal reaches consensus."""
        ...
    
    def check_bft_threshold(self, votes: list[Vote], faulty_nodes: int) -> bool:
        """Verify that consensus is achievable despite faulty nodes."""
        ...

class MultiVMConsensus:
    """Distributed consensus across VM boundaries using geometric message passing."""
    
    def __init__(self, local_engine: ConsensusEngine, peer_nodes: list[str]):
        ...
    
    def propose_to_peers(self, proposal: dict) -> ConsensusResult:
        """Broadcast a proposal to the peer lattice and collect remote votes."""
        ...
    
    def receive_remote_vote(self, vote: Vote) -> None:
        """Ingest a vote from a remote node into the local lattice."""
        ...

## TESTS
- test_single_vm_consensus_passes: 3 votes, 2 approve, 1 reject, weighted > threshold → approved
- test_bft_threshold_enforced: 4 nodes, 1 faulty, need 3 agree → 2 agree fails
- test_weighted_confidence_affects_result: low-confidence votes weigh less than high-confidence
- test_multi_vm_consensus_aggregates: local + 2 remote votes → correct aggregation
- test_faulty_node_vote_excluded: vote from known faulty node is excluded from count

## COMMIT
Message: "feat(consensus): port consensus engine from legacy Phoenix"
