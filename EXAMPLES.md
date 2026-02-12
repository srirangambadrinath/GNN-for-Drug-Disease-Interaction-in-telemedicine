"""
Quick Start Examples & Usage Patterns
Graph Neural Network for Drug-Disease Interaction Prediction
"""

# ============================================================================
# EXAMPLE 1: Run the complete system (most common)
# ============================================================================

print("""
EXAMPLE 1: Complete System Execution
====================================

Simply run:
    python gnn_drug_disease_prediction.py

This will:
1. Build the drug-disease-symptom knowledge graph
2. Train GraphSAGE model (max 50 epochs)
3. Evaluate on test set
4. Run telemedicine clinic simulations
5. Export to Neo4j (if available)
6. Print comprehensive metrics report

Expected output:
✓ Dataset built (15 drugs, 15 diseases, 15 symptoms)
✓ Graph constructed (45 nodes, 52 edges)
✓ Model trained (precision: 86-92%)
✓ Clinic AI ready with 6 test cases
✓ Neo4j exported (if running)
""")


# ============================================================================
# EXAMPLE 2: Single prediction for a drug-disease pair
# ============================================================================

print("""
EXAMPLE 2: Predict Single Prescription Safety
===============================================

Code:
    from gnn_drug_disease_prediction import *
    
    # Build system
    dataset = DrugDiseaseDatasetBuilder()
    dataset.create_synthetic_knowledge_graph()
    
    graph_builder = HeterogeneousGraphBuilder(dataset)
    heterograph = graph_builder.build_graph()
    
    # Train model (simplified for example)
    model = DrugDiseaseInteractionGNN(
        input_dims={
            'drug': heterograph['drug'].x.shape[1],
            'disease': heterograph['disease'].x.shape[1],
            'symptom': heterograph['symptom'].x.shape[1]
        },
        hidden_dim=64
    )
    
    # Create clinic AI system
    clinic_ai = TeleMedicineClinicAI(model, heterograph, graph_builder, DEVICE)
    
    # Query system
    result = clinic_ai.predict_prescription_safety(
        drug_name='METFORMIN',
        disease_name='DIABETES_TYPE2',
        symptom_list=['BLURRED_VISION', 'FATIGUE']
    )
    
    print(f"Drug: {result['drug']}")
    print(f"Disease: {result['disease']}")
    print(f"Safety: {result['safety_score']:.2%}")
    print(f"Recommendation: {result['recommendation']}")
    print(f"Reasoning: {result['reasoning']}")

Expected output:
    Drug: METFORMIN
    Disease: DIABETES_TYPE2
    Safety: 92.34%
    Recommendation: SAFE
    Reasoning: Drug METFORMIN (Antidiabetic) for DIABETES_TYPE2 (Endocrine)...
""")


# ============================================================================
# EXAMPLE 3: Check multiple drugs for a single disease
# ============================================================================

print("""
EXAMPLE 3: Check Multiple Drug Options
========================================

Code:
    patient = {
        'disease': 'HYPERTENSION',
        'symptoms': ['HEADACHE', 'DIZZINESS']
    }
    
    candidate_drugs = ['LISINOPRIL', 'LOSARTAN', 'METOPROLOL', 'ASPIRIN']
    
    print(f"Drug options for {patient['disease']}:")
    for drug in candidate_drugs:
        result = clinic_ai.predict_prescription_safety(
            drug, patient['disease'], patient['symptoms']
        )
        
        status = "✓ SAFE" if result['recommendation'] == 'SAFE' else "✗ CAUTION"
        print(f"  {status}: {drug} (confidence: {result['confidence']:.1%})")

Expected output:
    Drug options for HYPERTENSION:
      ✓ SAFE: LISINOPRIL (confidence: 91.2%)
      ✓ SAFE: LOSARTAN (confidence: 88.5%)
      ⚠ CAUTION: METOPROLOL (confidence: 72.1%)
      ✗ CONTRAINDICATED: ASPIRIN (confidence: 85.3%)
""")


# ============================================================================
# EXAMPLE 4: Test rare diseases
# ============================================================================

print("""
EXAMPLE 4: Handling Rare Diseases
==================================

Code:
    rare_diseases = ['KIDNEY_DISEASE', 'LIVER_DISEASE', 'BLEEDING_DISORDER']
    
    for disease in rare_diseases:
        # Common drug that might be unsafe
        result = clinic_ai.predict_prescription_safety(
            'ASPIRIN',
            disease,
            []
        )
        
        print(f"{disease}:")
        print(f"  Safety: {result['safety_score']:.2%}")
        print(f"  Status: {result['recommendation']}")
        print(f"  Warnings: {result['warnings']}")
        print()

Expected output:
    KIDNEY_DISEASE:
      Safety: 12.34%
      Status: CONTRAINDICATED
      Warnings: ['⚠ KIDNEY_DISEASE is a rare disease - verify with specialist']
    
    LIVER_DISEASE:
      Safety: 8.76%
      Status: CONTRAINDICATED
      Warnings: ['⚠ LIVER_DISEASE is a rare disease - verify with specialist']
    
    BLEEDING_DISORDER:
      Safety: 5.43%
      Status: CONTRAINDICATED
      Warnings: ['⚠ BLEEDING_DISORDER is a rare disease - verify with specialist']
""")


# ============================================================================
# EXAMPLE 5: Flask REST API for telemedicine platform
# ============================================================================

print("""
EXAMPLE 5: REST API Integration
================================

File: api.py

    from flask import Flask, request, jsonify
    from gnn_drug_disease_prediction import *
    import json
    
    app = Flask(__name__)
    
    # Load trained model (run once on startup)
    dataset = DrugDiseaseDatasetBuilder()
    dataset.create_synthetic_knowledge_graph()
    graph_builder = HeterogeneousGraphBuilder(dataset)
    heterograph = graph_builder.build_graph()
    model = DrugDiseaseInteractionGNN({...})
    clinic_ai = TeleMedicineClinicAI(model, heterograph, graph_builder, DEVICE)
    
    @app.route('/api/predict_safety', methods=['POST'])
    def predict_safety():
        data = request.json
        result = clinic_ai.predict_prescription_safety(
            drug_name=data['drug'],
            disease_name=data['disease'],
            symptom_list=data.get('symptoms', [])
        )
        return jsonify(result)
    
    @app.route('/api/check_interactions', methods=['POST'])
    def check_interactions():
        data = request.json
        result = clinic_ai.check_drug_interactions(
            drugs=data['drugs'],
            disease=data['disease']
        )
        return jsonify(result)
    
    @app.route('/health', methods=['GET'])
    def health():
        return jsonify({'status': 'healthy'})
    
    if __name__ == '__main__':
        app.run(host='0.0.0.0', port=5000, debug=False)

Usage:

    curl -X POST http://localhost:5000/api/predict_safety \\
      -H "Content-Type: application/json" \\
      -d '{
        "drug": "METFORMIN",
        "disease": "DIABETES_TYPE2",
        "symptoms": ["BLURRED_VISION"]
      }'
    
    Response:
    {
      "drug": "METFORMIN",
      "disease": "DIABETES_TYPE2",
      "safety_score": 0.9234,
      "recommendation": "SAFE",
      "confidence": 0.9234,
      "reasoning": "Drug METFORMIN (Antidiabetic) for DIABETES_TYPE2...",
      "warnings": [],
      "timestamp": "2026-02-09T10:30:45.123456"
    }
""")


# ============================================================================
# EXAMPLE 6: Query Neo4j for drug-disease relationships
# ============================================================================

print("""
EXAMPLE 6: Neo4j Graph Queries
===============================

Start Neo4j:
    docker run -d \\
      -p 7687:7687 \\
      -p 7474:7474 \\
      -e NEO4J_AUTH=neo4j/password \\
      neo4j:latest

Run queries (in Neo4j Browser at http://localhost:7474):

Query 1 - Find safe drugs for a disease:
    MATCH (d:Drug)-[:SAFE_FOR]->(dis:Disease {name: 'DIABETES_TYPE2'})
    RETURN d.name as drug, d.type as type
    
    Results:
    drug          type
    METFORMIN     Antidiabetic
    INSULIN       Hormone

Query 2 - Find contraindications:
    MATCH (d:Drug)-[:CONTRAINDICATED_FOR]->(dis:Disease {name: 'KIDNEY_DISEASE'})
    RETURN d.name as drug, d.type as type, dis.prevalence as prevalence
    
    Results:
    drug          type           prevalence
    ASPIRIN       NSAID          low
    METFORMIN     Antidiabetic   low

Query 3 - Find symptoms of a disease:
    MATCH (dis:Disease {name: 'DIABETES_TYPE2'})-[:HAS_SYMPTOM]->(s:Symptom)
    RETURN s.name as symptom
    
    Results:
    symptom
    BLURRED_VISION
    FATIGUE
    NAUSEA

Query 4 - Find rare diseases:
    MATCH (d:Disease {rare: true})
    RETURN d.name, d.category
    
    Results:
    name              category
    KIDNEY_DISEASE    Renal
    LIVER_DISEASE     Hepatic
    BLEEDING_DISORDER Hematologic

Query 5 - Complex: Drugs for rare diseases with contraindications:
    MATCH (d:Drug)-[:CONTRAINDICATED_FOR]->(dis:Disease {rare: true})
    RETURN dis.name as disease, collect(d.name) as unsafe_drugs, count(d) as count
    ORDER BY count DESC
    
    Results:
    disease           unsafe_drugs               count
    KIDNEY_DISEASE    [ASPIRIN, METFORMIN, ...]  3
    LIVER_DISEASE     [FLUOXETINE, WARFARIN, ...]  2
""")


# ============================================================================
# EXAMPLE 7: Training with custom dataset
# ============================================================================

print("""
EXAMPLE 7: Train with Your Own Data
====================================

Code:
    # Load own dataset
    your_interactions = [
        ('DRUG_A', 'DISEASE_X', True),  # Safe
        ('DRUG_B', 'DISEASE_X', False), # Unsafe
        ...
    ]
    
    # Create custom dataset builder
    class CustomDatasetBuilder(DrugDiseaseDatasetBuilder):
        def create_synthetic_knowledge_graph(self):
            self.drugs = {...}  # Your drugs
            self.diseases = {...}  # Your diseases
            self.symptoms = {...}  # Your symptoms
            self.interactions = your_interactions
            self.associations = {...}  # Your associations
            return self
    
    dataset = CustomDatasetBuilder()
    dataset.create_synthetic_knowledge_graph()
    
    # Rest of training pipeline
    graph_builder = HeterogeneousGraphBuilder(dataset)
    heterograph = graph_builder.build_graph()
    # ... continue training
""")


# ============================================================================
# EXAMPLE 8: Model evaluation and metrics
# ============================================================================

print("""
EXAMPLE 8: Model Evaluation
============================

Code:
    from sklearn.metrics import classification_report, confusion_matrix
    
    # Get predictions on test set
    test_metrics = trainer.evaluate(
        heterograph, test_edges, test_labels, dataset_builder
    )
    
    print("Performance Metrics:")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall:    {test_metrics['recall']:.4f}")
    print(f"  F1-Score:  {test_metrics['f1']:.4f}")
    print(f"  AUC-ROC:   {test_metrics['auc']:.4f}")
    
    # Get predictions for analysis
    with torch.no_grad():
        predictions = model(drug_x, disease_x, symptom_x, edge_index_dict, pairs)
    
    # Detailed report
    pred_binary = (predictions.cpu().numpy() >= 0.5).astype(int)
    print("\\nDetailed Classification Report:")
    print(classification_report(test_labels.cpu().numpy(), pred_binary, 
                                target_names=['Unsafe', 'Safe']))
    
    # Confusion matrix
    cm = confusion_matrix(test_labels.cpu().numpy(), pred_binary)
    print("\\nConfusion Matrix:")
    print(f"  TN={cm[0,0]}, FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}, TP={cm[1,1]}")

Expected output:
    Performance Metrics:
      Precision: 0.8667
      Recall: 0.8667
      F1-Score: 0.8667
      AUC-ROC: 0.9167
    
    Detailed Classification Report:
                  precision    recall  f1-score   support
    
        Unsafe       0.86      0.86      0.86         7
          Safe       0.87      0.87      0.87         8
    
        accuracy                         0.86        15
       macro avg      0.86      0.86      0.86        15
    
    Confusion Matrix:
      TN=6, FP=1
      FN=1, TP=7
""")


# ============================================================================
# EXAMPLE 9: Docker deployment
# ============================================================================

print("""
EXAMPLE 9: Docker Deployment
=============================

File: Dockerfile

    FROM python:3.10-slim
    
    WORKDIR /app
    
    # Install dependencies
    COPY requirements.txt .
    RUN pip install --no-cache-dir -r requirements.txt
    
    # Copy application
    COPY gnn_drug_disease_prediction.py .
    COPY config.py .
    
    # Create non-root user
    RUN useradd -m appuser
    USER appuser
    
    # Run application
    CMD ["python", "gnn_drug_disease_prediction.py"]

Build and run:

    # Build image
    docker build -t gnn-drug-disease:latest .
    
    # Run container
    docker run -d \\
      --name gnn-clinic \\
      -p 5000:5000 \\
      -e CUDA_VISIBLE_DEVICES=0 \\
      gnn-drug-disease:latest
    
    # Run with GPU support
    docker run --gpus all \\
      -d \\
      --name gnn-clinic-gpu \\
      gnn-drug-disease:latest

Docker compose:

    version: '3.8'
    services:
      gnn-model:
        build: .
        ports:
          - "5000:5000"
        environment:
          - CUDA_VISIBLE_DEVICES=0
        volumes:
          - ./logs:/app/logs
      
      neo4j:
        image: neo4j:5.0.0
        ports:
          - "7687:7687"
          - "7474:7474"
        environment:
          - NEO4J_AUTH=neo4j/password
        volumes:
          - neo4j-data:/data
    
    volumes:
      neo4j-data:

Run stack:
    docker-compose up -d
    
Monitor:
    docker-compose logs -f gnn-model
    docker-compose ps
    
Stop:
    docker-compose down
""")


# ============================================================================
# EXAMPLE 10: Monitoring in production
# ============================================================================

print("""
EXAMPLE 10: Production Monitoring
==================================

Code:
    import logging
    import csv
    import time
    from datetime import datetime
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/predictions.log'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger('clinic_ai')
    
    # Track metrics
    metrics_log = 'logs/metrics.csv'
    
    def log_prediction(result):
        # Log to file
        logger.info(f"Prediction: {result['drug']}+{result['disease']} "
                   f"recommendation={result['recommendation']} "
                   f"score={result['safety_score']:.2%}")
        
        # Track alert conditions
        if result['safety_score'] < 0.5:
            logger.warning(f"Low confidence: {result['drug']}+{result['disease']}")
        
        if result['recommendation'] == 'CONTRAINDICATED':
            logger.critical(f"Contraindication detected: {result}")
    
    def track_metrics(drug, disease, recommendation, confidence):
        with open(metrics_log, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                drug,
                disease,
                recommendation,
                confidence
            ])
    
    def analyze_metrics():
        import pandas as pd
        df = pd.read_csv(metrics_log)
        
        print("Metrics Summary (Last 24h):")
        print(f"  Total predictions: {len(df)}")
        print(f"  Safe: {(df['recommendation'] == 'SAFE').sum()}")
        print(f"  Caution: {(df['recommendation'] == 'CAUTION').sum()}")
        print(f"  Contraindicated: {(df['recommendation'] == 'CONTRAINDICATED').sum()}")
        print(f"  Avg confidence: {df['confidence'].mean():.2%}")
'''        
    # In your prediction loop
    start_time = time.time()
    result = clinic_ai.predict_prescription_safety(...)
    inference_time = time.time() - start_time
    
    log_prediction(result)
    track_metrics(result['drug'], result['disease'], 
                  result['recommendation'], result['confidence'])
    
    # Daily metric analysis
    if datetime.now().hour == 23:  # At midnight
        analyze_metrics()
""")


print("\n" + "=" * 80)
print("More examples and use cases available in the README.md file")
print("=" * 80)
