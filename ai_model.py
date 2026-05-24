import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
from datetime import datetime

class AIExcelMapper:
    def __init__(self, model_path='models/ai_model.pkl', encoder_path='models/encoders.pkl'):
        self.model = None
        self.encoders = {}
        self.model_path = model_path
        self.encoder_path = encoder_path
        self.learning_history = []
        
        # إنشاء مجلد النماذج إذا لم يكن موجوداً
        os.makedirs('models', exist_ok=True)
        
        # تحميل النموذج إن وجد
        self.load_model()
    
    def analyze_template(self, template_df):
        """
        تحليل قالب Excel وفهم هيكل البيانات
        """
        analysis = {
            'columns': list(template_df.columns),
            'dtypes': template_df.dtypes.to_dict(),
            'shape': template_df.shape,
            'missing_values': template_df.isnull().sum().to_dict()
        }
        return analysis
    
    def prepare_data(self, source_df, template_columns):
        """
        تحضير البيانات المصدرية لمطابقة القالب
        """
        prepared_data = pd.DataFrame()
        
        # محاولة مطابقة الأعمدة تلقائياً
        source_cols = source_df.columns.tolist()
        
        for template_col in template_columns:
            # البحث عن عمود متشابه في المصدر
            match_found = False
            for source_col in source_cols:
                if self._similarity_score(template_col.lower(), source_col.lower()) > 0.7:
                    prepared_data[template_col] = source_df[source_col]
                    match_found = True
                    break
            
            # إذا لم نجد تطابق، أضف عمود فارغ
            if not match_found:
                prepared_data[template_col] = np.nan
        
        return prepared_data
    
    def _similarity_score(self, str1, str2):
        """
        حساب درجة التشابه بين نصين
        """
        # طريقة بسيطة للتحقق من التشابه
        matches = sum(1 for a, b in zip(str1, str2) if a == b)
        return matches / max(len(str1), len(str2))
    
    def train(self, data_df, feedback_df):
        """
        تدريب النموذج على البيانات والتغذية الراجعة
        """
        try:
            # تحضير البيانات
            X = data_df.copy()
            y = feedback_df.copy()
            
            # ترميز البيانات النصية
            for column in X.columns:
                if X[column].dtype == 'object':
                    if column not in self.encoders:
                        self.encoders[column] = LabelEncoder()
                    X[column] = self.encoders[column].fit_transform(X[column].astype(str))
            
            # تدريب النموذج
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
            
            # إزالة الصفوف الفارغة
            valid_idx = ~(X.isnull().any(axis=1) | y.isnull().any(axis=1))
            X = X[valid_idx]
            y = y[valid_idx]
            
            if len(X) > 0:
                self.model.fit(X.fillna(0), y.fillna(0))
                
                # حفظ التاريخ التعليمي
                self.learning_history.append({
                    'timestamp': datetime.now().isoformat(),
                    'samples': len(X),
                    'accuracy': self.model.score(X.fillna(0), y.fillna(0))
                })
                
                # حفظ النموذج
                self.save_model()
                
                return True
        except Exception as e:
            print(f"خطأ في التدريب: {str(e)}")
            return False
    
    def predict(self, input_df):
        """
        التنبؤ بالبيانات المفقودة
        """
        if self.model is None:
            return input_df
        
        try:
            X = input_df.copy()
            
            # تطبيق نفس الترميز المستخدم في التدريب
            for column in X.columns:
                if column in self.encoders:
                    X[column] = self.encoders[column].transform(X[column].astype(str))
                elif X[column].dtype == 'object':
                    X[column] = pd.Categorical(X[column]).codes
            
            predictions = self.model.predict(X.fillna(0))
            return predictions
        except Exception as e:
            print(f"خطأ في التنبؤ: {str(e)}")
            return input_df
    
    def learn_from_feedback(self, original_df, corrected_df):
        """
        التعلم من تصحيحات المستخدم
        """
        # حفظ البيانات الصحيحة
        if len(corrected_df) > 0:
            self.train(original_df, corrected_df)
    
    def save_model(self):
        """
        حفظ النموذج والمشفرات
        """
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.encoders, self.encoder_path)
    
    def load_model(self):
        """
        تحميل النموذج المحفوظ
        """
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
        if os.path.exists(self.encoder_path):
            self.encoders = joblib.load(self.encoder_path)
    
    def get_statistics(self):
        """
        الحصول على إحصائيات التعلم
        """
        return {
            'is_trained': self.model is not None,
            'learning_history': self.learning_history,
            'total_trainings': len(self.learning_history),
            'last_training': self.learning_history[-1] if self.learning_history else None
        }
