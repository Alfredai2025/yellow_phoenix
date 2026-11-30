"""Harvest domains — the gap-analysis taxonomy.

Source: neuro_mesh_organizer.py BRAIN_REGIONS (red-phoenix era,
May 2026; recovered from Documents/Yellow July New back up/
ported_harvester/, 2026-09-25).

Ported: id, name, description, keywords ONLY.
Dropped: sqlite schema, concept routing, colors, parent_region —
the harvest-targets reader needs the taxonomy, not the old
concept-graph plumbing.
"""

DOMAINS = [
    {"id": "cortex_ml", "name": "Cortex: Machine Learning", "description": "Core machine learning theory, algorithms, models, and training methodologies",
     "keywords": ['machine_learning', 'deep_learning', 'neural_network', 'supervised_learning', 'unsupervised_learning', 'self_supervised', 'transfer_learning', 'meta_learning', 'ensemble', 'gradient_descent', 'backpropagation', 'overfitting', 'generalization', 'feature_engineering', 'dimensionality_reduction', 'clustering', 'classification', 'regression', ' svm', 'random_forest', 'boosting', 'bagging', 'cross_validation']},
    {"id": "cortex_dl", "name": "Cortex: Deep Learning", "description": "Neural architectures, transformers, CNNs, RNNs, and advanced deep learning",
     "keywords": ['deep_learning', 'neural_network', 'transformer', 'cnn', 'rnn', 'lstm', 'gru', 'attention', 'resnet', 'bert', 'gpt', 'autoencoder', 'gan', 'vae', 'dropout', 'batch_normalization', 'activation_function', 'convolutional', 'recurrent', 'feedforward', 'multilayer_perceptron', 'weight_initialization']},
    {"id": "cortex_rl", "name": "Cortex: Reinforcement Learning", "description": "Agents, policies, rewards, game theory, and autonomous decision-making",
     "keywords": ['reinforcement_learning', 'q_learning', 'policy_gradient', 'actor_critic', 'ppo', 'dqn', 'monte_carlo', 'temporal_difference', 'markov_decision', 'reward_shaping', 'exploration_exploitation', 'multi_armed_bandit', 'dynamic_programming', 'value_iteration', 'policy_iteration']},
    {"id": "cortex_nlp", "name": "Cortex: Language & Communication", "description": "Natural language processing, large language models, text understanding",
     "keywords": ['nlp', 'natural_language_processing', 'transformer', 'bert', 'gpt', 'llm', 'large_language_model', 'tokenization', 'embedding', 'word2vec', 'seq2seq', 'machine_translation', 'sentiment_analysis', 'named_entity_recognition', 'question_answering', 'summarization', 'dialogue', 'speech_recognition', 'text_generation', 'prompt_engineering', 'in_context_learning']},
    {"id": "cortex_cv", "name": "Cortex: Vision & Perception", "description": "Computer vision, image processing, object detection, scene understanding",
     "keywords": ['computer_vision', 'image_processing', 'object_detection', 'segmentation', 'classification', 'cnn', 'resnet', 'yolo', 'face_recognition', 'optical_character_recognition', 'image_generation', 'style_transfer', 'medical_imaging', 'remote_sensing', 'video_analysis']},
    {"id": "cortex_gen", "name": "Cortex: Generative AI", "description": "Generative models, diffusion, creative AI, synthesis",
     "keywords": ['generative', 'gan', 'vae', 'diffusion_model', 'stable_diffusion', 'image_generation', 'text_to_image', 'music_generation', 'synthetic_data', 'procedural_generation', 'style_transfer', 'variational_inference']},
    {"id": "cortex_kg", "name": "Cortex: Knowledge & Reasoning", "description": "Knowledge graphs, ontologies, symbolic AI, logic, reasoning",
     "keywords": ['knowledge_graph', 'ontology', 'semantic_web', 'rdf', 'sparql', 'reasoning', 'inference', 'expert_system', 'logic_programming', 'description_logic', 'knowledge_representation', 'symbolic_ai', 'causal_inference', 'bayesian_network', 'probabilistic_graphical_model']},
    {"id": "cortex_ma", "name": "Cortex: Multi-Agent Systems", "description": "Swarm intelligence, game theory, coordination, decentralized systems",
     "keywords": ['multi_agent', 'swarm_intelligence', 'game_theory', 'mechanism_design', 'coordination', 'cooperation', 'competition', 'auction', 'voting', 'consensus', 'byzantine_fault_tolerance', 'distributed_consensus', 'collective_intelligence', 'emergent_behavior']},
    {"id": "motor_robotics", "name": "Motor: Robotics & Control", "description": "Robots, manipulation, motion planning, control theory",
     "keywords": ['robotics', 'robot', 'manipulation', 'grasping', 'motion_planning', 'path_planning', 'slam', 'localization', 'navigation', 'control_theory', 'pid_controller', 'optimal_control', 'model_predictive_control', 'kinematics', 'dynamics', 'sensor_fusion', 'actuator']},
    {"id": "motor_auto", "name": "Motor: Autonomy", "description": "Self-driving vehicles, autonomous systems, perception-action loops",
     "keywords": ['autonomous_vehicle', 'self_driving', 'autopilot', 'perception', 'sensor_fusion', 'lidar', 'radar', 'computer_vision', 'path_planning', 'collision_avoidance', 'behavioral_cloning', 'imitation_learning']},
    {"id": "limbic_risk", "name": "Limbic: Risk & Uncertainty", "description": "Risk management, uncertainty quantification, safety, robustness",
     "keywords": ['risk', 'risk_management', 'uncertainty', 'robustness', 'safety', 'reliability', 'fault_tolerance', 'failure_mode', 'stress_testing', 'monte_carlo_simulation', 'sensitivity_analysis', 'scenario_analysis', 'value_at_risk', 'expected_shortfall', 'tail_risk']},
    {"id": "limbic_finance", "name": "Limbic: Finance & Markets", "description": "Trading, portfolio management, market microstructure, quantitative finance",
     "keywords": ['finance', 'trading', 'portfolio', 'asset_pricing', 'market_microstructure', 'quantitative_finance', 'algorithmic_trading', 'high_frequency_trading', 'arbitrage', 'option_pricing', 'black_scholes', 'time_series', 'volatility', 'garch', 'factor_model', 'capm', 'behavioral_finance']},
    {"id": "limbic_ethics", "name": "Limbic: Ethics & Safety", "description": "AI ethics, fairness, bias, alignment, explainability",
     "keywords": ['ethics', 'fairness', 'bias', 'transparency', 'explainability', 'interpretability', 'accountability', 'privacy', 'alignment', 'ai_safety', 'value_alignment', 'beneficial_ai', 'responsible_ai', 'algorithmic_fairness', 'discrimination', 'surveillance']},
    {"id": "memory_data", "name": "Memory: Data Systems", "description": "Databases, data lakes, streaming, storage, retrieval",
     "keywords": ['database', 'data_lake', 'data_warehouse', 'stream_processing', 'etl', 'apache_spark', 'hadoop', 'nosql', 'sql', 'indexing', 'query_optimization', 'transaction', 'acid', 'cap_theorem', 'distributed_storage', 'blockchain', 'ipfs']},
    {"id": "memory_ir", "name": "Memory: Information Retrieval", "description": "Search engines, recommender systems, ranking, filtering",
     "keywords": ['information_retrieval', 'search_engine', 'recommender_system', 'collaborative_filtering', 'content_based_filtering', 'ranking', 'pagerank', 'tfidf', 'inverted_index', 'semantic_search', 'query_expansion', 'relevance_feedback', 'personalization']},
    {"id": "network_sys", "name": "Network: Systems & Infrastructure", "description": "Distributed systems, networking, cloud, microservices",
     "keywords": ['distributed_system', 'microservices', 'kubernetes', 'docker', 'cloud_computing', 'serverless', 'edge_computing', 'load_balancing', 'service_mesh', 'consensus', 'raft', 'paxos', 'gossip_protocol', 'network_protocol', 'tcp_ip', 'http', 'grpc', 'message_queue']},
    {"id": "network_sec", "name": "Network: Security", "description": "Cybersecurity, cryptography, threat detection, privacy",
     "keywords": ['cybersecurity', 'cryptography', 'encryption', 'authentication', 'authorization', 'threat_detection', 'intrusion_detection', 'malware_analysis', 'penetration_testing', 'zero_trust', 'blockchain_security', 'smart_contract', 'homomorphic_encryption', 'zero_knowledge_proof', 'differential_privacy']},
    {"id": "stem_math", "name": "STEM: Mathematics", "description": "Pure and applied mathematics, optimization, statistics",
     "keywords": ['optimization', 'linear_algebra', 'calculus', 'probability', 'statistics', 'stochastic_process', 'differential_equation', 'graph_theory', 'topology', 'number_theory', 'combinatorics', 'information_theory', 'entropy', 'kl_divergence', 'fourier_transform']},
    {"id": "stem_quantum", "name": "STEM: Quantum Computing", "description": "Quantum algorithms, qubits, quantum machine learning",
     "keywords": ['quantum_computing', 'quantum_algorithm', 'qubit', 'quantum_circuit', 'quantum_entanglement', 'quantum_supremacy', 'shor_algorithm', 'grover_algorithm', 'quantum_machine_learning', 'quantum_error_correction']},
    {"id": "stem_bio", "name": "STEM: Computational Biology", "description": "Bioinformatics, genomics, drug discovery, systems biology",
     "keywords": ['computational_biology', 'bioinformatics', 'genomics', 'proteomics', 'drug_discovery', 'molecular_dynamics', 'protein_folding', 'gene_expression', 'phylogenetics', 'metagenomics', 'crispr', 'systems_biology', 'population_genetics', 'structural_biology']},
    {"id": "stem_phys", "name": "STEM: Physics & Simulation", "description": "Computational physics, climate, materials, astrophysics",
     "keywords": ['computational_physics', 'climate_modeling', 'materials_science', 'astrophysics', 'cosmology', 'condensed_matter', 'fluid_dynamics', 'finite_element', 'molecular_simulation', 'monte_carlo', 'nuclear_physics', 'particle_physics', 'quantum_mechanics']},
    {"id": "social_econ", "name": "Social: Economics & Society", "description": "Economics, social networks, computational social science",
     "keywords": ['economics', 'game_theory', 'social_network', 'computational_social_science', 'behavioral_economics', 'mechanism_design', 'market_design', 'network_economics', 'inequality', 'urban_planning', 'transportation']},
    {"id": "social_hci", "name": "Social: Human-Computer Interaction", "description": "UX, accessibility, social computing, augmented reality",
     "keywords": ['human_computer_interaction', 'user_experience', 'usability', 'accessibility', 'augmented_reality', 'virtual_reality', 'social_computing', 'computer_supported_collaborative_work', 'affective_computing', 'wearable_computing']},
    {"id": "software_eng", "name": "Software: Engineering", "description": "Programming languages, compilers, testing, verification",
     "keywords": ['software_engineering', 'programming_language', 'compiler', 'static_analysis', 'formal_verification', 'model_checking', 'software_testing', 'unit_testing', 'continuous_integration', 'devops', 'version_control', 'code_review', 'refactoring']},
]
