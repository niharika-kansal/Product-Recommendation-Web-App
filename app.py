from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import os
from recommendation_model import get_recommender

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Initialize the recommender once at startup using singleton pattern

ai_recommender = get_recommender()


# Routes
@app.route('/')
def home():
    """Home endpoint with API documentation"""
    return jsonify({
        "message": "🎯 Furniture AI Recommendation API",
        "version": "1.0",
        "endpoints": {
            "/": "API Documentation",
            "/recommend/similar/<product_id>": "Get similar products",
            "/recommend/category/<category>": "Get category recommendations", 
            "/recommend/trending": "Get trending products",
            "/search": "Search products",
            "/categories": "Get all categories",
            "/products": "Get all products",
            "/products/<product_id>": "Get product details",
            "/health": "Health check"
        },
        "example_usage": {
            "similar_products": "/recommend/similar/02593e81-5c09-5069-8516-b0b29f439ded?limit=5",
            "category_products": "/recommend/category/Doormats?limit=5",
            "search": "/search?q=office chair&limit=5"
        }
    })

@app.route('/recommend/similar/<product_id>')
def recommend_similar(product_id):
    """Get similar product recommendations"""
    try:
        # Get query parameters
        limit = int(request.args.get('limit', 5))
        include_descriptions = request.args.get('descriptions', 'true').lower() == 'true'
        
        # Get recommendations from AI model
        recommendations = ai_recommender.get_similar_products(
            product_id, 
            n_recommendations=limit,
            include_creative_descriptions=include_descriptions
        )
        
        if not recommendations:
            return jsonify({
                "error": "No recommendations found",
                "product_id": product_id
            }), 404
        
        return jsonify({
            "success": True,
            "product_id": product_id,
            "recommendations": recommendations,
            "count": len(recommendations),
            "type": "similar_products"
        })
        
    except Exception as e:
        return jsonify({
            "error": str(e),
            "product_id": product_id
        }), 500

@app.route('/recommend/category/<category>')
def recommend_category(category):
    """Get recommendations by category"""
    try:
        limit = int(request.args.get('limit', 5))
        
        recommendations = ai_recommender.get_category_recommendations(
            category, 
            n_recommendations=limit
        )
        
        if not recommendations:
            return jsonify({
                "error": "No products found in this category",
                "category": category
            }), 404
        
        return jsonify({
            "success": True,
            "category": category,
            "recommendations": recommendations,
            "count": len(recommendations),
            "type": "category_recommendations"
        })
        
    except Exception as e:
        return jsonify({
            "error": str(e),
            "category": category
        }), 500

@app.route('/recommend/trending')
def recommend_trending():
    """Get trending products"""
    try:
        limit = int(request.args.get('limit', 5))
        
        recommendations = ai_recommender.get_trending_products(
            n_recommendations=limit
        )
        
        return jsonify({
            "success": True,
            "recommendations": recommendations,
            "count": len(recommendations),
            "type": "trending_products"
        })
        
    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

@app.route('/search')
def search_products():
    """Search products using AI"""
    try:
        query = request.args.get('q', '')
        limit = int(request.args.get('limit', 5))
        
        if not query:
            return jsonify({
                "error": "Query parameter 'q' is required"
            }), 400
        
        results = ai_recommender.search_products(query, n_results=limit)
        
        return jsonify({
            "success": True,
            "query": query,
            "results": results,
            "count": len(results),
            "type": "search_results"
        })
        
    except Exception as e:
        return jsonify({
            "error": str(e),
            "query": query
        }), 500

@app.route('/categories')
def get_categories():
    """Get all available categories"""
    try:
        categories = []
        for cat in ai_recommender.df['primary_category'].unique():
            if cat and cat != 'Furniture':
                categories.append(cat)
        
        return jsonify({
            "success": True,
            "categories": sorted(list(set(categories))),
            "count": len(categories)
        })
        
    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

@app.route('/products')
def get_all_products():
    """Get all products (paginated)"""
    try:
        page = int(request.args.get('page', 1))
        limit = int(request.args.get('limit', 20))
        
        start_idx = (page - 1) * limit
        end_idx = start_idx + limit
        
        products = []
        for _, product in ai_recommender.df.iloc[start_idx:end_idx].iterrows():
            products.append({
                'uniq_id': product['uniq_id'],
                'title': product['title'],
                'brand': product['brand'],
                'price': product['price'],
                'primary_category': product['primary_category'],
                'image': product['primary_image']
            })
        
        return jsonify({
            "success": True,
            "products": products,
            "page": page,
            "limit": limit,
            "total_products": len(ai_recommender.df),
            "has_next": end_idx < len(ai_recommender.df)
        })
        
    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500

@app.route('/products/<product_id>')
def get_product_details(product_id):
    """Get detailed information about a specific product"""
    try:
        product = ai_recommender.df[ai_recommender.df['uniq_id'] == product_id]
        
        if len(product) == 0:
            return jsonify({
                "error": "Product not found",
                "product_id": product_id
            }), 404
        
        product_data = product.iloc[0]
        
        response = {
            "success": True,
            "product": {
                'uniq_id': product_data['uniq_id'],
                'title': product_data['title'],
                'brand': product_data['brand'],
                'description': product_data['description'],
                'price': product_data['price'],
                'categories': product_data['categories'],
                'primary_category': product_data['primary_category'],
                'material': product_data['material'],
                'color': product_data['color'],
                'images': product_data['images'],
                'manufacturer': product_data['manufacturer'],
                'package_dimensions': product_data['package_dimensions'],
                'country_of_origin': product_data['country_of_origin'],
                'image': product_data['primary_image'],
                'ai_description': ai_recommender.generate_ai_description({
                    'title': product_data['title'],
                    'brand': product_data['brand'],
                    'material': product_data['material'],
                    'color': product_data['color'],
                    'categories': product_data['categories'],
                    'price': product_data['price']
                })
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({
            "error": str(e),
            "product_id": product_id
        }), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": True,
        "total_products": len(ai_recommender.df),
        "categories_count": ai_recommender.df['primary_category'].nunique()
    })

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "error": "Endpoint not found",
        "message": "Check the API documentation at /"
    }), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({
        "error": "Internal server error",
        "message": "Something went wrong on our end"
    }), 500

if __name__ == '__main__':
    print("🌟 Starting Furniture AI Recommendation API...")
    print("📚 API Documentation: http://localhost:5000")
    print("🔍 Health Check: http://localhost:5000/health")
    app.run(debug=False, host='0.0.0.0', port=5000)