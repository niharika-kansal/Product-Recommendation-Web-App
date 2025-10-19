import os

# Global singleton instance
_recommender_instance = None

def get_recommender():
    """Get singleton recommender instance - prevents multiple loading"""
    global _recommender_instance
    if _recommender_instance is None:
        print("🚀 Initializing AI Recommendation Engine...")
        _recommender_instance = FurnitureAIRecommender('intern_data_ikarus.csv')
        print("✅ AI Engine Ready!")
    else:
        print("✅ Using existing AI Engine instance")
    return _recommender_instance
import pandas as pd
import numpy as np
import re
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class FurnitureAIRecommender:
    """AI-Powered Furniture Recommendation Engine"""
    
    def __init__(self, data_path='intern_data_ikarus.csv'):
        self.data_path = data_path
        self.models_loaded = False
        self.df = None
        self.tfidf = None
        self.feature_vectors = None
        self.kmeans = None
        
        # Load data and models
        self.load_all_models()
        print("🚀 AI Furniture Recommendation Engine Ready!")
    
    def load_all_models(self):
        """Load data and build models"""
        if self.models_loaded:
            return
            
        print("📊 Loading and preprocessing dataset...")
        self.df = self.load_and_preprocess_data(self.data_path)
        
        print("🔄 Building AI models...")
        self.build_ai_models()
        
        self.models_loaded = True
        print("✅ All models loaded successfully!")
    
    def load_and_preprocess_data(self, data_path):
        """Load and preprocess the furniture dataset"""
        print("📊 Loading and preprocessing dataset...")
        df = pd.read_csv(data_path)
        
        # Handle missing values
        df['description'] = df['description'].fillna('')
        df['categories'] = df['categories'].fillna('[]')
        df['material'] = df['material'].fillna('Unknown')
        df['color'] = df['color'].fillna('Unknown')
        df['brand'] = df['brand'].fillna('Unknown')
        
        # Clean price
        df['price_clean'] = df['price'].apply(self.clean_price)
        
        # Extract primary image
        df['primary_image'] = df['images'].apply(self.extract_primary_image)
        
        # Extract primary category
        df['primary_category'] = df['categories'].apply(self.extract_primary_category)
        
        # Create AI features
        df['ai_features'] = df.apply(self.create_ai_features, axis=1)
        
        print(f"✅ Processed {len(df)} furniture products")
        return df
    
    def clean_price(self, price):
        """Clean and convert price to float"""
        if pd.isna(price):
            return 0.0
        if isinstance(price, (int, float)):
            return float(price)
        
        price_str = str(price)
        price_clean = re.sub(r'[^\d.]', '', price_str)
        try:
            return float(price_clean) if price_clean else 0.0
        except:
            return 0.0
    
    def extract_primary_image(self, images_str):
        """Extract primary image URL"""
        if pd.isna(images_str) or images_str == '[]':
            return None
        try:
            images = eval(images_str) if isinstance(images_str, str) else images_str
            return images[0].strip() if images else None
        except:
            return None
    
    def extract_primary_category(self, categories_str):
        """Extract primary category from categories list"""
        if pd.isna(categories_str) or categories_str == '[]':
            return 'Furniture'
        try:
            categories = eval(categories_str) if isinstance(categories_str, str) else categories_str
            return categories[-1] if categories else 'Furniture'
        except:
            return 'Furniture'
    
    def create_ai_features(self, row):
        """Create combined features for AI similarity analysis"""
        features = []
        
        # Title and description (most important)
        features.append(str(row['title']))
        features.append(str(row['description']))
        
        # Categories (structured information)
        if not pd.isna(row['categories']) and row['categories'] != '[]':
            try:
                categories = eval(row['categories']) if isinstance(row['categories'], str) else row['categories']
                features.extend([f"category_{cat.lower()}" for cat in categories])
            except:
                features.append(str(row['categories']))
        
        # Material and color (visual characteristics)
        features.append(f"material_{str(row['material']).lower()}")
        features.append(f"color_{str(row['color']).lower()}")
        
        # Brand
        features.append(str(row['brand']))
        
        return ' '.join(features)
    
    def build_ai_models(self):
        """Build AI models for recommendations"""
        print("🔄 Building AI models...")
        
        # TF-IDF Vectorizer for text similarity
        self.tfidf = TfidfVectorizer(
            stop_words='english',
            max_features=2000,
            ngram_range=(1, 3),  # Capture phrases like "shoe rack", "bathroom vanity"
            min_df=2,
            max_df=0.8
        )
        
        self.feature_vectors = self.tfidf.fit_transform(self.df['ai_features'])
        
        # Product clustering
        self.build_product_clusters()
        
        print("✅ AI models trained successfully")
    
    def build_product_clusters(self):
        """Cluster products for better recommendations"""
        # Create features for clustering
        self.df['title_length'] = self.df['title'].apply(lambda x: len(str(x)))
        self.df['desc_length'] = self.df['description'].apply(lambda x: len(str(x)))
        
        cluster_features = ['title_length', 'desc_length', 'price_clean']
        for col in cluster_features:
            self.df[col] = self.df[col].fillna(self.df[col].median())
        
        # Scale features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(self.df[cluster_features])
        
        # K-means clustering
        self.kmeans = KMeans(n_clusters=10, random_state=42, n_init=10)
        self.df['product_cluster'] = self.kmeans.fit_predict(features_scaled)
    
    def generate_ai_description(self, product_data):
        """Generate creative product description using AI templates"""
        title = product_data.get('title', 'Furniture Piece')
        brand = product_data.get('brand', '')
        material = product_data.get('material', 'premium materials')
        color = product_data.get('color', 'elegant')
        categories = product_data.get('categories', '[]')
        price = product_data.get('price', '')
        
        # Extract category context
        category_context = "home decor"
        try:
            if isinstance(categories, str):
                cat_list = eval(categories)
                if cat_list:
                    category_context = cat_list[-1].lower()
        except:
            pass
        
        # AI Description Templates
        templates = [
            f"✨ **Elevate Your Space**: The {title} from {brand} combines sophisticated design with exceptional functionality. Crafted from {material} in a stunning {color} finish, this piece transforms your {category_context} with timeless elegance and practical utility.",
            
            f"🎨 **Design Excellence**: Discover the {title} where {brand}'s craftsmanship meets innovative design. Featuring premium {material} construction and a beautiful {color} palette, this masterpiece redefines modern {category_context} with its perfect blend of form and function.",
            
            f"🏡 **Smart Living Solution**: The {title} by {brand} offers the perfect solution for organized living. Made from durable {material} and finished in elegant {color}, this versatile piece enhances your {category_context} while providing exceptional value and style.",
            
            f"🌟 **Premium Quality**: Experience unparalleled quality with the {title} from {brand}. Constructed from high-grade {material} and featuring a sophisticated {color} design, this exceptional furniture piece brings luxury and practicality to your {category_context}."
        ]
        
        description = np.random.choice(templates)
        
        # Add price context if available
        if price and price != '$0.00':
            price_enhancements = [
                f" Available at an incredible value of {price}.",
                f" Premium quality accessible at {price}.",
                f" Invest in lasting style for only {price}.",
                f" Exceptional design offered at {price}."
            ]
            description += np.random.choice(price_enhancements)
        
        return description
    
    def get_similar_products(self, product_id, n_recommendations=5, include_creative_descriptions=True):
        """Get AI-powered similar product recommendations"""
        if product_id not in self.df['uniq_id'].values:
            return {"error": "Product not found"}
        
        product_idx = self.df[self.df['uniq_id'] == product_id].index[0]
        product_data = self.df.iloc[product_idx]
        
        # Calculate similarity scores
        similarity_scores = cosine_similarity(
            self.feature_vectors[product_idx], 
            self.feature_vectors
        ).flatten()
        
        # Get top recommendations (excluding the query product)
        similar_indices = similarity_scores.argsort()[-(n_recommendations + 1):-1][::-1]
        
        recommendations = []
        for idx in similar_indices:
            product = self.df.iloc[idx]
            
            recommendation = {
                'uniq_id': product['uniq_id'],
                'title': product['title'],
                'brand': product['brand'],
                'price': product['price'],
                'similarity_score': float(similarity_scores[idx]),
                'categories': product['categories'],
                'primary_category': product['primary_category'],
                'image': product['primary_image'],
                'cluster': int(product['product_cluster'])
            }
            
            if include_creative_descriptions:
                recommendation['ai_description'] = self.generate_ai_description({
                    'title': product['title'],
                    'brand': product['brand'],
                    'material': product['material'],
                    'color': product['color'],
                    'categories': product['categories'],
                    'price': product['price']
                })
            
            recommendations.append(recommendation)
        
        return recommendations
    
    def get_category_recommendations(self, category, n_recommendations=5):
        """Get recommendations by category"""
        category_products = self.df[
            self.df['primary_category'].str.contains(category, case=False, na=False) |
            self.df['categories'].str.contains(category, case=False, na=False)
        ]
        
        if len(category_products) == 0:
            return []
        
        if len(category_products) > n_recommendations:
            category_products = category_products.sample(n=n_recommendations, random_state=42)
        
        recommendations = []
        for _, product in category_products.iterrows():
            recommendation = {
                'uniq_id': product['uniq_id'],
                'title': product['title'],
                'brand': product['brand'],
                'price': product['price'],
                'categories': product['categories'],
                'primary_category': product['primary_category'],
                'image': product['primary_image'],
                'ai_description': self.generate_ai_description({
                    'title': product['title'],
                    'brand': product['brand'],
                    'material': product['material'],
                    'color': product['color'],
                    'categories': product['categories'],
                    'price': product['price']
                })
            }
            recommendations.append(recommendation)
        
        return recommendations
    
    def get_trending_products(self, n_recommendations=5):
        """Get trending products (higher price as proxy for premium)"""
        trending = self.df.nlargest(n_recommendations, 'price_clean')
        
        recommendations = []
        for _, product in trending.iterrows():
            recommendation = {
                'uniq_id': product['uniq_id'],
                'title': product['title'],
                'brand': product['brand'],
                'price': product['price'],
                'categories': product['categories'],
                'primary_category': product['primary_category'],
                'image': product['primary_image'],
                'ai_description': self.generate_ai_description({
                    'title': product['title'],
                    'brand': product['brand'],
                    'material': product['material'],
                    'color': product['color'],
                    'categories': product['categories'],
                    'price': product['price']
                })
            }
            recommendations.append(recommendation)
        
        return recommendations
    
    def search_products(self, query, n_results=5):
        """Search products using AI similarity"""
        # Transform query using the same TF-IDF
        query_vector = self.tfidf.transform([query.lower()])
        
        # Calculate similarity with all products
        similarity_scores = cosine_similarity(query_vector, self.feature_vectors).flatten()
        
        # Get top results
        top_indices = similarity_scores.argsort()[-n_results:][::-1]
        
        results = []
        for idx in top_indices:
            product = self.df.iloc[idx]
            results.append({
                'uniq_id': product['uniq_id'],
                'title': product['title'],
                'brand': product['brand'],
                'price': product['price'],
                'similarity_score': float(similarity_scores[idx]),
                'primary_category': product['primary_category'],
                'image': product['primary_image']
            })
        
        return results

# Update API functions to use singleton
_recommender_instance = None

def get_recommender():
    """Get singleton recommender instance"""
    global _recommender_instance
    if _recommender_instance is None:
        _recommender_instance = FurnitureAIRecommender()
    return _recommender_instance

def ai_recommend_similar(product_id, n_recommendations=5):
    """AI-powered similar product recommendations"""
    recommender = get_recommender()
    recommendations = recommender.get_similar_products(product_id, n_recommendations)
    
    return {
        "recommendations": recommendations,
        "count": len(recommendations),
        "type": "ai_similarity",
        "product_id": product_id
    }

def ai_recommend_category(category, n_recommendations=5):
    """AI-powered category recommendations"""
    recommender = get_recommender()
    recommendations = recommender.get_category_recommendations(category, n_recommendations)
    
    return {
        "recommendations": recommendations,
        "count": len(recommendations),
        "type": "ai_category",
        "category": category
    }

def ai_recommend_trending(n_recommendations=5):
    """AI-powered trending recommendations"""
    recommender = get_recommender()
    recommendations = recommender.get_trending_products(n_recommendations)
    
    return {
        "recommendations": recommendations,
        "count": len(recommendations),
        "type": "ai_trending"
    }

def ai_search_products(query, n_results=5):
    """AI-powered product search"""
    recommender = get_recommender()
    results = recommender.search_products(query, n_results)
    
    return {
        "results": results,
        "count": len(results),
        "query": query,
        "type": "ai_search"
    }

# Test the AI Model
if __name__ == "__main__":
    print("🧪 Testing AI Furniture Recommendation Model...")
    print("=" * 60)
    
    # Initialize AI recommender using singleton
    ai_recommender = get_recommender()
    
    # Test 1: Similar product recommendations
    print("\n1. 🤖 AI SIMILAR PRODUCT RECOMMENDATIONS:")
    test_product_id = "02593e81-5c09-5069-8516-b0b29f439ded"  # Your shoe rack
    similar_recs = ai_recommend_similar(test_product_id, 3)
    print(json.dumps(similar_recs, indent=2))
    
    # Test 2: Category recommendations
    print("\n2. 📁 AI CATEGORY RECOMMENDATIONS:")
    category_recs = ai_recommend_category("Doormats", 2)
    print(json.dumps(category_recs, indent=2))
    
    # Test 3: Trending products
    print("\n3. ⭐ AI TRENDING RECOMMENDATIONS:")
    trending_recs = ai_recommend_trending(2)
    print(json.dumps(trending_recs, indent=2))
    
    # Test 4: AI Search
    print("\n4. 🔍 AI PRODUCT SEARCH:")
    search_results = ai_search_products("office chair", 2)
    print(json.dumps(search_results, indent=2))
    
    print("\n✅ AI Recommendation Model Test Completed!")
    print("📁 Ready for Backend Integration (Flask API)")
    print("🎯 Ready for Frontend Integration (React)")
    print("🗄️  Ready for Vector Database Integration")