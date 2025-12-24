import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


def load_data_from_file(file_path, delimiter=' ', header=None, with_label=False):
    """
    텍스트 파일에서 데이터를 읽어 DataFrame으로 변환
    
    Args:
        file_path: 데이터 파일 경로
        delimiter: 데이터 구분자 (기본값: 공백)
        header: 헤더 행 번호 (None이면 첫 번째 행이 헤더)
        with_label: True이면 마지막 컬럼을 정답 레이블로 읽음
        
    Returns:
        timestamp, temperature, humidity, usage 컬럼을 가진 DataFrame
        (with_label=True일 경우 'label' 컬럼도 포함)
        
    예제:
        # 파일 형식: 2024-01-01 10:00:00 22.5 45.3 125.4
        df = load_data_from_file('power_data.txt')
        
        # 정답 레이블 포함: 2024-01-01 10:00:00 22.5 45.3 125.4 정상
        df = load_data_from_file('eval_data.txt', with_label=True)
    """
    try:
        if with_label:
            df = pd.read_csv(
                file_path,
                sep=delimiter,
                header=header,
                names=['timestamp', 'temperature', 'humidity', 'usage', 'label'],
                dtype={
                    'timestamp': str,
                    'temperature': float,
                    'humidity': float,
                    'usage': float,
                    'label': str
                }
            )
        else:
            df = pd.read_csv(
                file_path,
                sep=delimiter,
                header=header,
                names=['timestamp', 'temperature', 'humidity', 'usage'],
                dtype={
                    'timestamp': str,
                    'temperature': float,
                    'humidity': float,
                    'usage': float
                }
            )
        
        # timestamp(str)를 datetime 형으로 변환
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        print(f"✓ 데이터 로드 완료: {len(df)} 개의 행")
        print(f"  날짜 범위: {df['timestamp'].min()} ~ {df['timestamp'].max()}")
        
        return df
    except Exception as e:
        print(f"❌ 파일 읽기 오류: {e}")
        return None


class PowerUsageAnomalyDetector:
    """
    비지도 학습을 사용하여 전력 사용량의 정상/낭비를 판단하는 AI 모델
    """
    
    def __init__(self, contamination=0.05):
        """
        Args:
            contamination: 이상치 비율 (기본값 5%)
        """
        self.scaler = StandardScaler()
        self.model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100
        )
        self.pca = PCA(n_components=3) # 시각화 용도
        self.is_fitted = False
        self.feature_names = ['hour', 'temperature', 'humidity', 'usage']
        self.model_path = 'power_usage_model.pkl'
        self.scaler_path = 'power_usage_scaler.pkl'
        # 베이스라인 회귀 모델 (문맥적 기대 사용량 예측)
        
        self.baseline_model = RandomForestRegressor(n_estimators=200, random_state=42)
        self.baseline_fitted = False
        self.baseline_path = 'power_usage_baseline.pkl'
        # 잔차 z-score 임계값 (기본 1.5σ 이상)
        self.residual_z_threshold = 1.5
    
    
    def extract_features(self, df):
        """
        타임스탬프에서 시간 정보를 추출
        
        Args:
            df: timestamp, temperature, humidity, usage 컬럼을 가진 DataFrame
            
        Returns:
            처리된 DataFrame
        """
        df = df.copy()
        
        # timestamp를 datetime으로 변환
        if isinstance(df['timestamp'].iloc[0], str):
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # 시간 정보 추출 (학습에 사용)
        df['hour'] = df['timestamp'].dt.hour
        
        return df
    

    def prepare_features(self, df):
        """
        학습을 위한 특징 선택 및 정규화
        """
        feature_columns = ['hour', 'temperature', 'humidity', 'usage']
        X = df[feature_columns].values
        X_scaled = self.scaler.fit_transform(X)
        return X_scaled
    

    def fit(self, df):
        """
        비지도 학습 모델 학습
        
        Args:
            df: timestamp, temperature, humidity, usage 컬럼을 가진 DataFrame
        """
        # 특징 추출
        df_processed = self.extract_features(df)
        
        # 특징 준비
        feature_columns = ['hour', 'temperature', 'humidity', 'usage']
        X = df_processed[feature_columns].values
        X_scaled = self.scaler.fit_transform(X)
        
        # 모델 학습 (Isolation Forest)
        self.model.fit(X_scaled)
        self.is_fitted = True

        # 베이스라인 회귀 학습 (문맥: hour, temperature, humidity → usage)
        try:
            X_reg = df_processed[['hour', 'temperature', 'humidity']].values
            y_reg = df_processed['usage'].values
            self.baseline_model.fit(X_reg, y_reg)
            self.baseline_fitted = True
        except Exception as e:
            print(f"⚠️ 베이스라인 회귀 학습 중 오류: {e}")
        
        print(f"✓ 모델 학습 완료: {len(df)} 개의 데이터 포인트")
        return self
    

    def predict(self, df):
        """
        정상(1) / 이상(낭비)(-1) 판단
        
        Args:
            df: timestamp, temperature, humidity, usage 컬럼을 가진 DataFrame
            
        Returns:
            예측 결과를 포함한 DataFrame
        """
        if not self.is_fitted:
            raise ValueError("먼저 fit() 메서드로 모델을 학습해야 합니다.")
        
        # 특징 추출
        df_processed = self.extract_features(df)
        
        # 특징 준비
        feature_columns = ['hour', 'temperature', 'humidity', 'usage']
        X = df_processed[feature_columns].values
        X_scaled = self.scaler.transform(X)
        
        # 예측 (Isolation Forest)
        predictions = self.model.predict(X_scaled)
        anomaly_scores = self.model.score_samples(X_scaled)
        
        # 결과 추가
        df_result = df_processed.copy()
        df_result['status'] = pd.Series(predictions).map({1: '정상', -1: '낭비'}).values
        df_result['anomaly_score'] = anomaly_scores
        df_result['confidence'] = 1 - (anomaly_scores - anomaly_scores.min()) / \
                                 (anomaly_scores.max() - anomaly_scores.min()) if anomaly_scores.max() != anomaly_scores.min() else 0.5

        # 베이스라인 기대 사용량과 잔차 기반 결합 규칙
        if self.baseline_fitted:
            try:
                X_reg = df_processed[['hour', 'temperature', 'humidity']].values
                expected_usage = self.baseline_model.predict(X_reg)
                residual = df_processed['usage'].values - expected_usage
                # z-score 계산을 위한 표준편차 (데이터 분산이 0인 경우 보호)
                resid_std = np.std(residual)
                residual_z = residual / resid_std if resid_std > 1e-8 else residual
                waste_by_residual = residual_z > self.residual_z_threshold
                waste_by_if = (predictions == -1)
                combined_waste = np.logical_and(waste_by_residual, waste_by_if)
                df_result['expected_usage'] = expected_usage
                df_result['residual'] = residual
                df_result['residual_z'] = residual_z
                df_result['status_combined'] = np.where(combined_waste, '낭비', '정상')
            except Exception as e:
                print(f"⚠️ 베이스라인 결합 예측 중 오류: {e}")
                # 결합 상태가 실패하면 Isolation Forest 결과만 유지
                df_result['status_combined'] = df_result['status']
        
        return df_result
    

    def save_model(self):
        """
        학습된 모델을 파일로 저장
        """
        if not self.is_fitted:
            print("❌ 저장할 수 없음: 학습된 모델이 없습니다.")
            return False
        
        try:
            joblib.dump(self.model, self.model_path)
            joblib.dump(self.scaler, self.scaler_path)
            if self.baseline_fitted:
                joblib.dump(self.baseline_model, self.baseline_path)
            print(f"✓ 모델 저장 완료: {self.model_path}, {self.scaler_path}")
            if self.baseline_fitted:
                print(f"✓ 베이스라인 저장 완료: {self.baseline_path}")
            return True
        except Exception as e:
            print(f"❌ 모델 저장 실패: {e}")
            return False
    

    def load_model(self):
        """
        저장된 모델을 불러오기
        """
        if not os.path.exists(self.model_path) or not os.path.exists(self.scaler_path):
            print(f"❌ 저장된 모델을 찾을 수 없습니다.")
            print(f"   경로: {self.model_path}, {self.scaler_path}")
            return False
        
        try:
            self.model = joblib.load(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
            self.is_fitted = True
            # 베이스라인 존재 시 로드
            if os.path.exists(self.baseline_path):
                self.baseline_model = joblib.load(self.baseline_path)
                self.baseline_fitted = True
                print(f"✓ 베이스라인 로드 완료: {self.baseline_path}")
            print(f"✓ 모델 로드 완료: {self.model_path}, {self.scaler_path}")
            return True
        except Exception as e:
            print(f"❌ 모델 로드 실패: {e}")
            return False
    

    def delete_model(self):
        """
        저장된 모델 삭제
        """
        try:
            if os.path.exists(self.model_path):
                os.remove(self.model_path)
            if os.path.exists(self.scaler_path):
                os.remove(self.scaler_path)
            print("✓ 모델 삭제 완료")
            return True
        except Exception as e:
            print(f"❌ 모델 삭제 실패: {e}")
            return False
    

    def evaluate(self, results, y_true, status_column='status'):
        """
        Confusion Matrix와 평가 지표 계산
        
        Args:
            results: predict() 결과 DataFrame (status 컬럼 포함)
            y_true: 실제 정답 리스트 ('정상' 또는 '낭비')
            
        Returns:
            평가 지표 딕셔너리
        """
        # 예측 결과와 실제 값을 숫자로 변환
        if status_column not in results.columns:
            raise ValueError(f"'{status_column}' 컬럼이 존재하지 않습니다.")
        y_pred = results[status_column].map({'정상': 0, '낭비': 1}).values
        y_true_numeric = [0 if label == '정상' else 1 for label in y_true]
        
        # Confusion Matrix 계산
        cm = confusion_matrix(y_true_numeric, y_pred)
        
        # 평가 지표 계산
        accuracy = accuracy_score(y_true_numeric, y_pred)
        precision = precision_score(y_true_numeric, y_pred, zero_division=0)
        recall = recall_score(y_true_numeric, y_pred, zero_division=0)
        f1 = f1_score(y_true_numeric, y_pred, zero_division=0)
        
        # 분류 보고서
        report = classification_report(y_true_numeric, y_pred, 
                          target_names=['정상', '낭비'],
                          zero_division=0)
        
        metrics = {
            'confusion_matrix': cm,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'report': report,
            'y_true': y_true_numeric,
            'y_pred': y_pred
        }
        
        return metrics
    

    def visualize_confusion_matrix(self, metrics, title='Confusion Matrix', outfile='evaluation_results.png'):
        """
        Confusion Matrix와 평가 지표를 시각화
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Confusion Matrix 히트맵
        cm = metrics['confusion_matrix']
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, 
                   xticklabels=['Normal', 'Waste'], yticklabels=['Normal', 'Waste'],
                   ax=axes[0], cbar_kws={'label': 'Count'},
                   annot_kws={'size': 20, 'weight': 'bold'})
        axes[0].set_title(title, fontsize=16, fontweight='bold', pad=20)
        axes[0].set_ylabel('Actual', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Predicted', fontsize=14, fontweight='bold')
        axes[0].tick_params(axis='both', labelsize=12)
        
        # 평가 지표 테이블
        metrics_data = [
            ['Accuracy', f"{metrics['accuracy']:.4f}"],
            ['Precision', f"{metrics['precision']:.4f}"],
            ['Recall', f"{metrics['recall']:.4f}"],
            ['F1-Score', f"{metrics['f1']:.4f}"]
        ]
        
        axes[1].axis('tight')
        axes[1].axis('off')
        table = axes[1].table(cellText=metrics_data, 
                             colLabels=['Metric', 'Value'],
                             cellLoc='center', loc='center',
                             colWidths=[0.5, 0.5])
        table.auto_set_font_size(False)
        table.set_fontsize(13)
        table.scale(1, 3)
        
        # 헤더 스타일
        for i in range(2):
            table[(0, i)].set_facecolor('#2c3e50')
            table[(0, i)].set_text_props(weight='bold', color='white', size=13)
        
        # 셀 색상
        for i in range(1, len(metrics_data) + 1):
            table[(i, 0)].set_facecolor('#ecf0f1')
            table[(i, 1)].set_facecolor('#f8f9fa')
        
        axes[1].set_title('Evaluation Metrics', fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(outfile, dpi=300, bbox_inches='tight')
        print(f"✓ Evaluation results saved: {outfile}")
        plt.show()
    

    def print_evaluation_report(self, metrics, header='[Evaluation Results - Confusion Matrix]'):
        """
        평가 결과를 콘솔에 출력
        """
        print("\n" + "="*60)
        print(f"📋 {header}")
        print("="*60)
        
        cm = metrics['confusion_matrix']
        print(f"\n{'':15} Pred: Normal  Pred: Waste")
        print(f"Actual: Normal  {cm[0,0]:>8}      {cm[0,1]:>8}")
        print(f"Actual: Waste   {cm[1,0]:>8}      {cm[1,1]:>8}")
        
        print("\n" + "="*60)
        print("📊 [Evaluation Metrics]")
        print("="*60)
        print(f"Accuracy   : {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"Precision  : {metrics['precision']:.4f}")
        print(f"Recall     : {metrics['recall']:.4f}")
        print(f"F1-Score   : {metrics['f1']:.4f}")
        
        print("\n" + "="*60)
        print("📈 [Detailed Classification Report]")
        print("="*60)
        print(metrics['report'])
    

    def analyze(self, df):
        """
        통합 분석: 학습 후 예측
        """
        # 데이터 분할 (80% 학습, 20% 테스트)
        train_size = int(len(df) * 0.8)
        train_data = df.iloc[:train_size]
        test_data = df.iloc[train_size:]
        
        # 학습
        self.fit(train_data)
        
        # 예측
        results = self.predict(test_data)
        
        return results
    

    def get_statistics(self, results):
        """
        분석 결과 통계
        """
        normal_count = (results['status'] == '정상').sum()
        anomaly_count = (results['status'] == '낭비').sum()
        
        print("\n═══════════════════════════════════════")
        print("📊 분석 결과")
        print("═══════════════════════════════════════")
        print(f"정상 사용: {normal_count} 건 ({normal_count/len(results)*100:.1f}%)")
        print(f"낭비/이상: {anomaly_count} 건 ({anomaly_count/len(results)*100:.1f}%)")
        print(f"평균 사용량: {results['usage'].mean():.2f} kWh")
        print(f"정상 사용량 평균: {results[results['status']=='정상']['usage'].mean():.2f} kWh")
        if anomaly_count > 0:
            print(f"낭비 사용량 평균: {results[results['status']=='낭비']['usage'].mean():.2f} kWh")
        print("═══════════════════════════════════════\n")
    

    def visualize_results(self, results):
        """
        Matplotlib를 사용한 다각적 시각화
        """
        fig = plt.figure(figsize=(18, 14))
        
        # 색상 설정
        colors = {'정상': '#3498db', '낭비': '#e74c3c'}
        color_map = [colors[status] for status in results['status']]
        
        # 1. PCA를 이용한 2D 클러스터링 시각화 (이상치 레이블 추가)
        ax1 = plt.subplot(2, 3, 1)
        feature_columns = ['hour', 'temperature', 'humidity', 'usage']
        X = results[feature_columns].values
        normal_mask = results['status'] == '정상'
        anomaly_mask = results['status'] == '낭비'

        # 데이터가 2개 미만이면 PCA 불가능 → 안내만 표시
        if len(results) < 2:
            ax1.text(0.5, 0.5, 'PCA 시각화를 위해서는 최소 2개 이상의 데이터가 필요합니다.',
                     ha='center', va='center', fontsize=11, wrap=True)
            ax1.set_title('PCA 2D Clustering', fontsize=12, fontweight='bold')
            ax1.axis('off')
        else:
            X_scaled = self.scaler.transform(X)
            pca_2d = PCA(n_components=2)
            X_pca_2d = pca_2d.fit_transform(X_scaled)

            ax1.scatter(X_pca_2d[normal_mask, 0], X_pca_2d[normal_mask, 1], 
                       c='#3498db', alpha=0.6, s=100, edgecolors='black', linewidth=0.5, label='Normal')
            
            if anomaly_mask.sum() > 0:
                ax1.scatter(X_pca_2d[anomaly_mask, 0], X_pca_2d[anomaly_mask, 1], 
                           c='#e74c3c', alpha=0.8, s=200, marker='X', edgecolors='black', 
                           linewidth=1.5, label='Anomaly', zorder=5)
                
                # 이상치 포인트에 번호 라벨 추가
                anomaly_indices = np.where(anomaly_mask)[0]
                for idx in anomaly_indices:
                    ax1.annotate(f'A{idx}', (X_pca_2d[idx, 0], X_pca_2d[idx, 1]), 
                               fontsize=9, fontweight='bold', ha='center', va='center')
            
            ax1.set_xlabel(f'PC1 ({pca_2d.explained_variance_ratio_[0]:.1%})')
            ax1.set_ylabel(f'PC2 ({pca_2d.explained_variance_ratio_[1]:.1%})')
            ax1.set_title('PCA 2D Clustering', fontsize=12, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
        
        # 2. 시간에 따른 전력 사용량 (이상치 표시 및 좌표 추가)
        ax2 = plt.subplot(2, 3, 2)
        normal = results[results['status'] == '정상']
        anomaly = results[results['status'] == '낭비']
        ax2.plot(normal['timestamp'], normal['usage'], 'o-', color='#3498db', 
                label='Normal', linewidth=2, markersize=4, alpha=0.7)
        if len(anomaly) > 0:
            ax2.scatter(anomaly['timestamp'], anomaly['usage'], color='#e74c3c', 
                       s=200, marker='X', label='Anomaly', edgecolors='black', 
                       linewidth=2, zorder=5)
            
            # 이상치 좌표 표시
            for idx, row in anomaly.iterrows():
                ax2.annotate(f"{row['usage']:.1f}", xy=(row['timestamp'], row['usage']),
                           xytext=(5, 5), textcoords='offset points', fontsize=8, 
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
        
        ax2.set_xlabel('Time')
        ax2.set_ylabel('Usage (kWh)')
        ax2.set_title('Power Usage Over Time', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
        ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # 3. 온도 vs 습도 (색상: 사용량, 이상치 강조)
        ax3 = plt.subplot(2, 3, 3)
        scatter3 = ax3.scatter(results[normal_mask]['temperature'], 
                             results[normal_mask]['humidity'], 
                             c=results[normal_mask]['usage'], cmap='Blues', s=80, 
                             edgecolors='black', linewidth=0.5, alpha=0.7, label='Normal')
        
        if anomaly_mask.sum() > 0:
            scatter3b = ax3.scatter(results[anomaly_mask]['temperature'], 
                                  results[anomaly_mask]['humidity'], 
                                  c=results[anomaly_mask]['usage'], cmap='Reds', s=200, 
                                  marker='X', edgecolors='black', linewidth=2, 
                                  alpha=0.8, label='Anomaly', zorder=5)
        
        ax3.set_xlabel('Temperature (°C)')
        ax3.set_ylabel('Humidity (%)')
        ax3.set_title('Temperature vs Humidity (colored by Usage)', fontsize=12, fontweight='bold')
        cbar = plt.colorbar(scatter3, ax=ax3)
        cbar.set_label('Usage (kWh)')
        ax3.grid(True, alpha=0.3)
        ax3.legend()
        
        # 4. 이상 점수 분포
        ax4 = plt.subplot(2, 3, 4)
        ax4.hist(normal['anomaly_score'], bins=20, alpha=0.7, label='Normal', 
                color='#3498db', edgecolor='black')
        if len(anomaly) > 0:
            ax4.hist(anomaly['anomaly_score'], bins=10, alpha=0.7, label='Anomaly', 
                    color='#e74c3c', edgecolor='black')
            
            # 이상치 값에 수직선 추가
            for score in anomaly['anomaly_score']:
                ax4.axvline(score, color='#e74c3c', linestyle='--', linewidth=2, alpha=0.7)
        
        ax4.set_xlabel('Anomaly Score')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Anomaly Score Distribution', fontsize=12, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')
        
        # 5. 시간대별 평균 사용량
        ax5 = plt.subplot(2, 3, 5)
        hourly_avg = results.groupby('hour')['usage'].agg(['mean', 'std']).reset_index()
        bars = ax5.bar(hourly_avg['hour'], hourly_avg['mean'], 
                      yerr=hourly_avg['std'], color='#3498db', alpha=0.7, 
                      capsize=5, edgecolor='black')
        
        # 이상치가 있는 시간대 강조
        if len(anomaly) > 0:
            anomaly_hours = anomaly['hour'].values
            for bar, hour in zip(bars, hourly_avg['hour']):
                if hour in anomaly_hours:
                    bar.set_color('#e74c3c')
                    bar.set_alpha(0.8)
        
        ax5.set_xlabel('Hour of Day')
        ax5.set_ylabel('Average Usage (kWh)')
        ax5.set_title('Hourly Average Power Usage', fontsize=12, fontweight='bold')
        ax5.grid(True, alpha=0.3, axis='y')
        ax5.set_xticks(range(0, 24, 2))
        
        # 6. 신뢰도 vs 사용량 (이상치 표시 및 라벨)
        ax6 = plt.subplot(2, 3, 6)
        scatter6a = ax6.scatter(results[normal_mask]['usage'], 
                              results[normal_mask]['anomaly_score'], 
                              c=results[normal_mask]['hour'], cmap='hsv', s=80, 
                              edgecolors='black', linewidth=0.5, alpha=0.7, label='Normal')
        
        if anomaly_mask.sum() > 0:
            scatter6b = ax6.scatter(results[anomaly_mask]['usage'], 
                                  results[anomaly_mask]['anomaly_score'], 
                                  c=results[anomaly_mask]['hour'], cmap='hsv', s=200, 
                                  marker='X', edgecolors='black', linewidth=2, 
                                  alpha=0.9, label='Anomaly', zorder=5)
            
            # 이상치 좌표 표시
            for idx, row in anomaly.iterrows():
                ax6.annotate(f"({row['usage']:.1f}, {row['anomaly_score']:.2f})", 
                           xy=(row['usage'], row['anomaly_score']),
                           xytext=(10, 10), textcoords='offset points', fontsize=8,
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8),
                           arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'))
        
        ax6.set_xlabel('Usage (kWh)')
        ax6.set_ylabel('Anomaly Score')
        ax6.set_title('Usage vs Anomaly Score', fontsize=12, fontweight='bold')
        cbar6 = plt.colorbar(scatter6a, ax=ax6)
        cbar6.set_label('Hour')
        ax6.grid(True, alpha=0.3)
        ax6.legend()
        
        plt.tight_layout()
        plt.savefig('clustering_results.png', dpi=300, bbox_inches='tight')
        print("✓ 시각화 저장됨: clustering_results.png")
        plt.show()


# ============= 사용 예제 =============
if __name__ == "__main__":
    import sys
    
    # 메뉴 표시
    print("\n" + "="*50)
    print("   전력 사용량 이상 탐지 AI")
    print("="*50)
    print("\n📋 메뉴를 선택하세요:")
    print("  1. 🎓 학습 (Training) - 모델 학습")
    print("  2. 📊 평가 (Evaluation) - 학습된 모델 평가")
    print("  3. 🚀 적용 (Inference) - 새 데이터에 예측 적용")
    print("="*50 + "\n")
    
    choice = input("선택 (1/2/3): ").strip()
    
    detector = PowerUsageAnomalyDetector(contamination=0.15)
    
    if choice == "1":
        # ========== 1. 학습 ==========
        print("\n🎓 [학습 모드]\n")
        file_path = "train_data.txt"
        
        if not os.path.exists(file_path):
            print(f"❌ 파일을 찾을 수 없습니다: {file_path}")
            print(f"   학습 데이터 파일이 필요합니다: {file_path}")
            sys.exit(1)
        
        print(f"📂 파일에서 데이터 로드 중: {file_path}")
        data = load_data_from_file(file_path, delimiter=' ')
        
        if data is not None:
            print("\n🔄 모델을 새로 학습합니다.\n")
            detector.fit(data)
            detector.save_model()
            
            print("\n✅ 학습 완료!")
            print(f"   총 {len(data)} 개의 데이터로 모델 학습 완료")
            print("   모델이 저장되었습니다: power_usage_model.pkl, power_usage_scaler.pkl")
    
    elif choice == "2":
        # ========== 2. 평가 ==========
        print("\n📊 [평가 모드]\n")
        file_path = "eval_data.txt"
        
        if not os.path.exists(file_path):
            print(f"❌ 파일을 찾을 수 없습니다: {file_path}")
            print(f"   평가 데이터 파일이 필요합니다: {file_path}")
            sys.exit(1)
        
        # 모델 로드
        if not detector.load_model():
            print("❌ 학습된 모델을 찾을 수 없습니다.")
            print("   먼저 1번 [학습] 메뉴를 실행해주세요.")
            sys.exit(1)
        
        print(f"📂 파일에서 데이터 로드 중: {file_path}")
        data = load_data_from_file(file_path, delimiter=' ', with_label=True)
        
        if data is not None:
            # 정답 레이블 추출
            if 'label' not in data.columns:
                print("❌ 파일에 정답 레이블이 없습니다.")
                print("   파일 형식: timestamp temperature humidity usage label")
                sys.exit(1)
            
            y_true = data['label'].values
            
            # 평가용 데이터 (레이블 제외)
            data_without_label = data.drop(columns=['label'])
            
            print("\n🔍 학습된 모델로 평가 데이터를 평가합니다.\n")
            results = detector.predict(data_without_label)

            # 1) Isolation Forest 단독 결과
            metrics_if = detector.evaluate(results, y_true, status_column='status')
            detector.print_evaluation_report(metrics_if, header='[IF-only Evaluation]')
            detector.visualize_confusion_matrix(metrics_if, title='IF-only Confusion Matrix', outfile='evaluation_if.png')

            # 2) 결합 규칙 (Residual + IF) 결과: status_combined 존재 시에만
            if 'status_combined' in results.columns:
                metrics_combined = detector.evaluate(results, y_true, status_column='status_combined')
                detector.print_evaluation_report(metrics_combined, header='[Combined (Residual+IF) Evaluation]')
                detector.visualize_confusion_matrix(metrics_combined, title='Combined Confusion Matrix', outfile='evaluation_combined.png')
            
            # 이상치 출력
            anomalies = results[results['status_combined'] == '낭비'] if 'status_combined' in results.columns else results[results['status'] == '낭비']
            if len(anomalies) > 0:
                print("\n⚠️  낭비로 탐지된 시간대:")
                cols = ['timestamp', 'hour', 'temperature', 'humidity', 'usage', 'expected_usage', 'residual', 'residual_z', 'anomaly_score']
                available_cols = [c for c in cols if c in anomalies.columns]
                print(anomalies[available_cols].to_string())
            
            print("\n✅ 평가 완료!")
    
    elif choice == "3":
        # ========== 3. 적용 ==========
        print("\n🚀 [적용 모드]\n")
        file_path = "apply_data.txt"
        
        if not os.path.exists(file_path):
            print(f"❌ 파일을 찾을 수 없습니다: {file_path}")
            print(f"   적용 데이터 파일이 필요합니다: {file_path}")
            sys.exit(1)
        
        # 모델 로드
        if not detector.load_model():
            print("❌ 학습된 모델을 찾을 수 없습니다.")
            print("   먼저 1번 [학습] 메뉴를 실행해주세요.")
            sys.exit(1)
        
        print(f"📂 파일에서 데이터 로드 중: {file_path}")
        data = load_data_from_file(file_path, delimiter=' ')
        
        if data is not None:
            print("\n🎯 새 데이터에 모델을 적용합니다.\n")
            results = detector.predict(data)

            # 예측 결과 요약 출력
            status_col = 'status_combined' if 'status_combined' in results.columns else 'status'
            for idx, row in results.iterrows():
                decision = row[status_col]
                ts = row['timestamp']
                print(f"[AI 판단] {ts} → {decision} (usage={row['usage']:.2f}, temp={row['temperature']:.1f}, hum={row['humidity']:.1f})")
            
            # 사용자 피드백 수집: '정상'으로 확정 시 학습 데이터에 추가
            feedback_rows = []
            for idx, row in results.iterrows():
                decision = row[status_col]
                ts_str = row['timestamp'].strftime('%Y-%m-%d %H:%M:%S') if hasattr(row['timestamp'], 'strftime') else str(row['timestamp'])
                user_label = input(f"→ AI 판단은 '{decision}' 입니다. 실제 상태를 입력하세요 (정상/낭비, Enter=건너뛰기): ").strip()
                if user_label == "":
                    continue
                if user_label not in ['정상', '낭비']:
                    print("⚠️ 입력이 올바르지 않습니다. 건너뜁니다.")
                    continue
                if user_label == '정상':
                    feedback_rows.append({
                        'timestamp': ts_str,
                        'temperature': row['temperature'],
                        'humidity': row['humidity'],
                        'usage': row['usage']
                    })
                else:
                    print("(낭비로 표시됨: 학습 데이터에 추가하지 않습니다.)")

            if len(feedback_rows) > 0:
                train_path = "train_data.txt"
                if not os.path.exists(train_path):
                    print(f"❌ 학습 데이터 파일을 찾을 수 없습니다: {train_path}")
                    sys.exit(1)
                train_df = load_data_from_file(train_path, delimiter=' ')
                if train_df is None:
                    print("❌ 학습 데이터 로드 실패")
                    sys.exit(1)
                new_df = pd.DataFrame(feedback_rows)
                train_df = pd.concat([train_df, new_df], ignore_index=True)
                train_df.to_csv(train_path, sep=' ', header=False, index=False, date_format='%Y-%m-%d %H:%M:%S')
                print(f"✓ 사용자 피드백 {len(feedback_rows)}건을 학습 데이터에 추가했습니다.")

                # 추가 데이터로 재학습
                print("🔄 추가 데이터로 모델을 재학습합니다...")
                detector.fit(train_df)
                detector.save_model()
                print("✅ 재학습 및 모델 저장 완료")

            # 통계 출력
            detector.get_statistics(results)
            
            # 이상치 출력
            anomalies = results[results['status_combined'] == '낭비'] if 'status_combined' in results.columns else results[results['status'] == '낭비']
            if len(anomalies) > 0:
                print("⚠️  낭비로 탐지된 시간대:")
                cols = ['timestamp', 'hour', 'temperature', 'humidity', 'usage', 'expected_usage', 'residual', 'residual_z', 'anomaly_score']
                available_cols = [c for c in cols if c in anomalies.columns]
                print(anomalies[available_cols].to_string())
            
            # 시각화
            detector.visualize_results(results)
            
            print("\n✅ 적용 완료!")
    
    else:
        print("❌ 잘못된 선택입니다. (1/2/3 중 선택)")
        sys.exit(1)