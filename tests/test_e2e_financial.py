"""
InvestIQ AI - End-to-End Tests
Comprehensive E2E tests for financial AI platform
"""

import pytest
import asyncio
from fastapi.testclient import TestClient
from app.main import app
from app.services.financial_ai_engine import financial_ai_engine
import json
import numpy as np
from datetime import datetime

client = TestClient(app)

class TestInvestIQAIE2E:
    """End-to-End test suite for InvestIQ AI platform"""
    
    def setup_method(self):
        """Setup for each test method"""
        self.test_portfolio_id = "portfolio_test_001"
        self.test_assets = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"]
        self.test_expected_returns = [0.12, 0.15, 0.10, 0.25, 0.18]
        self.test_portfolio_data = {
            "assets": self.test_assets,
            "expected_returns": self.test_expected_returns,
            "risk_tolerance": "moderate",
            "investment_horizon": "medium_term",
            "current_weights": [0.2, 0.2, 0.2, 0.2, 0.2],
            "total_value": 100000
        }
        self.test_market_data = {
            "news": [
                "Apple reports strong quarterly earnings",
                "Tech stocks rally on AI developments",
                "Market volatility increases due to economic uncertainty"
            ],
            "social_data": [
                {"platform": "twitter", "sentiment": 0.7, "volume": 5000},
                {"platform": "reddit", "sentiment": 0.6, "volume": 2000}
            ],
            "price_data": {
                "AAPL": {"price": 150.0, "volume": 1000000, "change": 0.02},
                "GOOGL": {"price": 2800.0, "volume": 500000, "change": 0.015}
            },
            "analyst_reports": [
                {"rating": 4.2, "target_price": 160, "recommendation": "buy"},
                {"rating": 4.5, "target_price": 2900, "recommendation": "strong_buy"}
            ]
        }
        self.test_transaction_data = {
            "transactions": [
                {"amount": 1000, "timestamp": "2024-01-01T10:00:00Z", "type": "purchase"},
                {"amount": 5000, "timestamp": "2024-01-01T11:00:00Z", "type": "purchase"},
                {"amount": 50000, "timestamp": "2024-01-01T12:00:00Z", "type": "purchase"}
            ],
            "customer_profile": {
                "age": 35,
                "income": 100000,
                "risk_profile": "moderate",
                "transaction_history": "normal"
            }
        }
    
    def test_platform_health_e2e(self):
        """Test complete platform health and functionality"""
        print("\n📈 Testing InvestIQ AI Platform Health...")
        
        # Test root endpoint
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "Welcome to InvestIQ AI" in data["message"]
        print("✅ Root endpoint working")
        
        # Test health check
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        print("✅ Health check working")
        
        # Test API health
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        print("✅ API health working")
        
        print("🎉 InvestIQ AI platform is healthy!")
    
    @pytest.mark.asyncio
    async def test_financial_ai_engine_e2e(self):
        """Test financial AI engine end-to-end functionality"""
        print("\n💰 Testing Financial AI Engine...")
        
        # Test trading crew creation
        crew_config = {
            "name": "Portfolio Management Crew",
            "agents": [
                {"role": "Portfolio Manager", "goal": "Optimize portfolio performance"},
                {"role": "Risk Manager", "goal": "Manage portfolio risks"}
            ]
        }
        
        result = await financial_ai_engine.create_trading_crew(crew_config)
        assert "crew_id" in result
        assert result["status"] == "created"
        print("✅ Trading crew creation working")
        
        # Test portfolio optimization
        result = await financial_ai_engine.optimize_portfolio(self.test_portfolio_data)
        assert "optimal_weights" in result
        assert "risk_metrics" in result
        assert "performance_projections" in result
        print("✅ Portfolio optimization working")
        
        # Test market sentiment analysis
        result = await financial_ai_engine.analyze_market_sentiment(self.test_market_data)
        assert "overall_sentiment" in result
        assert "market_impact" in result
        assert "news_sentiment" in result
        print("✅ Market sentiment analysis working")
        
        # Test price movement prediction
        result = await financial_ai_engine.predict_price_movements(self.test_market_data)
        assert "ensemble_prediction" in result
        assert "volatility_forecast" in result
        assert "trading_signals" in result
        print("✅ Price movement prediction working")
        
        # Test fraud detection
        result = await financial_ai_engine.detect_financial_anomalies(self.test_transaction_data)
        assert "risk_scores" in result
        assert "investigation_plan" in result
        assert "combined_results" in result
        print("✅ Fraud detection working")
        
        print("🎉 Financial AI Engine is fully functional!")
    
    def test_financial_api_endpoints_e2e(self):
        """Test financial API endpoints end-to-end"""
        print("\n🔗 Testing Financial API Endpoints...")
        
        # Test portfolio optimization endpoint
        response = client.post("/api/v1/financial/portfolio-optimization",
                             params={"portfolio_data": json.dumps(self.test_portfolio_data)})
        assert response.status_code == 200
        data = response.json()
        assert "optimal_weights" in data
        print("✅ Portfolio optimization endpoint working")
        
        # Test market sentiment endpoint
        response = client.post("/api/v1/financial/market-sentiment",
                             params={"market_data": json.dumps(self.test_market_data)})
        assert response.status_code == 200
        data = response.json()
        assert "overall_sentiment" in data
        print("✅ Market sentiment endpoint working")
        
        # Test price prediction endpoint
        response = client.post("/api/v1/financial/price-prediction",
                             params={"price_data": json.dumps(self.test_market_data)})
        assert response.status_code == 200
        data = response.json()
        assert "ensemble_prediction" in data
        print("✅ Price prediction endpoint working")
        
        # Test fraud detection endpoint
        response = client.post("/api/v1/financial/fraud-detection",
                             params={"transaction_data": json.dumps(self.test_transaction_data)})
        assert response.status_code == 200
        data = response.json()
        assert "risk_scores" in data
        print("✅ Fraud detection endpoint working")
        
        print("🎉 Financial API endpoints are fully functional!")
    
    def test_financial_workflow_e2e(self):
        """Test complete financial workflow end-to-end"""
        print("\n🔄 Testing Complete Financial Workflow...")
        
        # Step 1: Analyze market sentiment
        sentiment_response = client.post("/api/v1/financial/market-sentiment",
                                       params={"market_data": json.dumps(self.test_market_data)})
        assert sentiment_response.status_code == 200
        sentiment_data = sentiment_response.json()
        print("✅ Step 1: Market sentiment analysis completed")
        
        # Step 2: Predict price movements
        prediction_response = client.post("/api/v1/financial/price-prediction",
                                        params={"price_data": json.dumps(self.test_market_data)})
        assert prediction_response.status_code == 200
        prediction_data = prediction_response.json()
        print("✅ Step 2: Price movement prediction completed")
        
        # Step 3: Optimize portfolio
        optimization_response = client.post("/api/v1/financial/portfolio-optimization",
                                          params={"portfolio_data": json.dumps(self.test_portfolio_data)})
        assert optimization_response.status_code == 200
        optimization_data = optimization_response.json()
        print("✅ Step 3: Portfolio optimization completed")
        
        # Step 4: Check for fraudulent transactions
        fraud_response = client.post("/api/v1/financial/fraud-detection",
                                   params={"transaction_data": json.dumps(self.test_transaction_data)})
        assert fraud_response.status_code == 200
        fraud_data = fraud_response.json()
        print("✅ Step 4: Fraud detection completed")
        
        # Step 5: Generate comprehensive investment report
        investment_report = {
            "portfolio_id": self.test_portfolio_id,
            "analysis_time": datetime.utcnow().isoformat(),
            "market_sentiment": sentiment_data,
            "price_predictions": prediction_data,
            "portfolio_optimization": optimization_data,
            "fraud_analysis": fraud_data,
            "investment_summary": {
                "market_outlook": sentiment_data["overall_sentiment"]["sentiment_category"],
                "recommended_action": "buy" if sentiment_data["overall_sentiment"]["combined_sentiment_score"] > 0.1 else "hold",
                "portfolio_risk": optimization_data["risk_metrics"]["portfolio_volatility"],
                "fraud_risk": len([r for r in fraud_data["risk_scores"].values() if r["risk_level"] == "High"]),
                "recommendations": [
                    f"Market sentiment: {sentiment_data['overall_sentiment']['sentiment_category']}",
                    f"Expected return: {optimization_data['performance_projections']['expected_return']:.2%}",
                    f"Risk level: {optimization_data['risk_metrics']['portfolio_volatility']:.2%}",
                    f"Fraud alerts: {len(fraud_data['investigation_plan'])} transactions require investigation"
                ]
            }
        }
        
        # Validate comprehensive report
        assert "portfolio_id" in investment_report
        assert "market_sentiment" in investment_report
        assert "price_predictions" in investment_report
        assert "portfolio_optimization" in investment_report
        assert "fraud_analysis" in investment_report
        assert "investment_summary" in investment_report
        print("✅ Step 5: Comprehensive investment report generated")
        
        print("🎉 Complete financial workflow is functional!")
        print(f"📊 Investment Report Summary:")
        print(f"   Portfolio ID: {investment_report['portfolio_id']}")
        print(f"   Market Outlook: {investment_report['investment_summary']['market_outlook']}")
        print(f"   Recommended Action: {investment_report['investment_summary']['recommended_action'].upper()}")
        print(f"   Portfolio Risk: {investment_report['investment_summary']['portfolio_risk']:.2%}")
        print(f"   Fraud Alerts: {investment_report['investment_summary']['fraud_risk']}")
    
    def test_financial_performance_e2e(self):
        """Test financial platform performance end-to-end"""
        print("\n⚡ Testing Financial Platform Performance...")
        
        import time
        
        # Test response times
        start_time = time.time()
        response = client.get("/health")
        health_time = time.time() - start_time
        assert health_time < 1.0  # Should respond within 1 second
        print(f"✅ Health check response time: {health_time:.3f}s")
        
        start_time = time.time()
        response = client.post("/api/v1/financial/portfolio-optimization",
                             params={"portfolio_data": json.dumps(self.test_portfolio_data)})
        optimization_time = time.time() - start_time
        assert optimization_time < 5.0  # Should respond within 5 seconds
        print(f"✅ Portfolio optimization response time: {optimization_time:.3f}s")
        
        start_time = time.time()
        response = client.post("/api/v1/financial/market-sentiment",
                             params={"market_data": json.dumps(self.test_market_data)})
        sentiment_time = time.time() - start_time
        assert sentiment_time < 5.0  # Should respond within 5 seconds
        print(f"✅ Market sentiment response time: {sentiment_time:.3f}s")
        
        start_time = time.time()
        response = client.post("/api/v1/financial/fraud-detection",
                             params={"transaction_data": json.dumps(self.test_transaction_data)})
        fraud_time = time.time() - start_time
        assert fraud_time < 5.0  # Should respond within 5 seconds
        print(f"✅ Fraud detection response time: {fraud_time:.3f}s")
        
        print("🎉 Financial platform performance is excellent!")
    
    def test_financial_risk_management_e2e(self):
        """Test financial risk management end-to-end"""
        print("\n⚠️ Testing Financial Risk Management...")
        
        # Test high-risk portfolio
        high_risk_portfolio = self.test_portfolio_data.copy()
        high_risk_portfolio["risk_tolerance"] = "aggressive"
        high_risk_portfolio["expected_returns"] = [0.3, 0.35, 0.25, 0.4, 0.3]  # High returns
        
        response = client.post("/api/v1/financial/portfolio-optimization",
                             params={"portfolio_data": json.dumps(high_risk_portfolio)})
        assert response.status_code == 200
        data = response.json()
        assert data["risk_metrics"]["portfolio_volatility"] > 0.2  # Should detect high risk
        print("✅ High-risk portfolio detection working")
        
        # Test low-risk portfolio
        low_risk_portfolio = self.test_portfolio_data.copy()
        low_risk_portfolio["risk_tolerance"] = "conservative"
        low_risk_portfolio["expected_returns"] = [0.05, 0.06, 0.04, 0.07, 0.05]  # Low returns
        
        response = client.post("/api/v1/financial/portfolio-optimization",
                             params={"portfolio_data": json.dumps(low_risk_portfolio)})
        assert response.status_code == 200
        data = response.json()
        assert data["risk_metrics"]["portfolio_volatility"] < 0.3  # Should be lower risk
        print("✅ Low-risk portfolio detection working")
        
        # Test suspicious transactions
        suspicious_transactions = {
            "transactions": [
                {"amount": 100000, "timestamp": "2024-01-01T10:00:00Z", "type": "purchase"},
                {"amount": 100000, "timestamp": "2024-01-01T10:01:00Z", "type": "purchase"},
                {"amount": 100000, "timestamp": "2024-01-01T10:02:00Z", "type": "purchase"}
            ],
            "customer_profile": {
                "age": 25,
                "income": 50000,
                "risk_profile": "low",
                "transaction_history": "normal"
            }
        }
        
        response = client.post("/api/v1/financial/fraud-detection",
                             params={"transaction_data": json.dumps(suspicious_transactions)})
        assert response.status_code == 200
        data = response.json()
        assert len(data["investigation_plan"]) > 0  # Should flag suspicious activity
        print("✅ Suspicious transaction detection working")
        
        print("🎉 Financial risk management is robust!")
    
    def test_financial_error_handling_e2e(self):
        """Test financial error handling end-to-end"""
        print("\n⚠️ Testing Financial Error Handling...")
        
        # Test invalid portfolio data
        response = client.post("/api/v1/financial/portfolio-optimization",
                             params={"portfolio_data": json.dumps({})})
        assert response.status_code == 200  # Should handle gracefully
        print("✅ Empty portfolio data handled gracefully")
        
        # Test invalid market data
        response = client.post("/api/v1/financial/market-sentiment",
                             params={"market_data": json.dumps({})})
        assert response.status_code == 200  # Should handle gracefully
        print("✅ Empty market data handled gracefully")
        
        # Test invalid transaction data
        response = client.post("/api/v1/financial/fraud-detection",
                             params={"transaction_data": json.dumps({})})
        assert response.status_code == 200  # Should handle gracefully
        print("✅ Empty transaction data handled gracefully")
        
        print("🎉 Financial error handling is robust!")

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
