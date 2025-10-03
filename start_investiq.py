#!/usr/bin/env python3
"""
InvestIQ AI - Financial Knowledge Intelligence Platform
Startup script for the InvestIQ AI server
"""

import os
import sys
import subprocess
import webbrowser
import time
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import fastapi
        import uvicorn
        import pandas
        import numpy
        logger.info("✅ All required dependencies are installed")
        return True
    except ImportError as e:
        logger.error(f"❌ Missing dependency: {e}")
        logger.info("Please run: pip install -r requirements.txt")
        return False

def start_server():
    """Start the InvestIQ AI server"""
    logger.info("📈 Starting InvestIQ AI - Financial Knowledge Intelligence Platform")
    
    # Check if we're in the right directory
    if not Path("backend/app/main.py").exists():
        logger.error("❌ Please run this script from the InvestIQ-AI directory")
        return False
    
    # Start the server
    try:
        logger.info("🌐 Starting FastAPI server on http://localhost:8000")
        logger.info("📚 API Documentation will be available at http://localhost:8000/docs")
        logger.info("📈 InvestIQ AI Financial Intelligence Platform is starting...")
        
        # Start server in background
        server_process = subprocess.Popen([
            sys.executable, "-m", "uvicorn", 
            "backend.app.main:app", 
            "--host", "0.0.0.0", 
            "--port", "8000",
            "--reload"
        ])
        
        # Wait a moment for server to start
        time.sleep(3)
        
        # Open browser
        try:
            webbrowser.open("http://localhost:8000")
            logger.info("🌐 Opened InvestIQ AI in your default browser")
        except:
            logger.info("🌐 Please open http://localhost:8000 in your browser")
        
        logger.info("🎯 InvestIQ AI is now running!")
        logger.info("📊 Features available:")
        logger.info("  📈 Market Intelligence")
        logger.info("  💰 Portfolio Optimization") 
        logger.info("  🎯 Trading Signals")
        logger.info("  📊 Risk Assessment")
        logger.info("  📰 News Sentiment Analysis")
        logger.info("  🔍 Technical Analysis")
        logger.info("  📈 Performance Analytics")
        logger.info("  🎪 Alternative Data")
        logger.info("  ⚡ Real-time Alerts")
        logger.info("  🧠 Investment Education")
        
        logger.info("\n🛑 Press Ctrl+C to stop the server")
        
        # Wait for user to stop
        try:
            server_process.wait()
        except KeyboardInterrupt:
            logger.info("\n🛑 Stopping InvestIQ AI server...")
            server_process.terminate()
            server_process.wait()
            logger.info("✅ InvestIQ AI server stopped")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to start server: {e}")
        return False

def main():
    """Main function"""
    print("=" * 80)
    print("📈 InvestIQ AI - Financial Knowledge Intelligence Platform")
    print("=" * 80)
    print("Democratizing financial intelligence through AI-powered market analysis")
    print("and personalized investment strategies.")
    print("=" * 80)
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Start server
    if not start_server():
        sys.exit(1)
    
    print("\n🎉 Thank you for using InvestIQ AI!")
    print("📈 Your financial intelligence is now powered by AI!")

if __name__ == "__main__":
    main()
