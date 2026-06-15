"""
E-commerce Conversion Prediction Pipeline
Author: Leslie Avelar
Email: leslie.calisto@gmail.com
Date: 2026-06-15

Pipeline completo: EDA → Modelo → Explicabilidade → Segmentação
"""

import subprocess
import sys

def run_pipeline():
    """Executa o pipeline completo"""
    
    print("=" * 60)
    print("E-COMMERCE CONVERSION PREDICTION PIPELINE")
    print("=" * 60)
    
    scripts = [
        ("scripts/analise_correlacao.py", "Executando EDA e Análise de Correlação..."),
        ("scripts/modelo_conversao.py", "Treinando Modelo RandomForest..."),
        ("scripts/shap_conversao.py", "Calculando Explicabilidade (SHAP)..."),
        ("scripts/recomendacoes.py", "Gerando Segmentação e Recomendações..."),
    ]
    
    for script, description in scripts:
        print(f"\n{'='*60}")
        print(f"✓ {description}")
        print(f"{'='*60}")
        try:
            subprocess.run([sys.executable, script], check=True)
        except subprocess.CalledProcessError as e:
            print(f"❌ Erro ao executar {script}")
            sys.exit(1)
    
    print("\n" + "=" * 60)
    print("✅ PIPELINE COMPLETO!")
    print("Resultados em: outputs/")
    print("=" * 60)

if __name__ == "__main__":
    run_pipeline()
