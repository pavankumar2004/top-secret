"""Test individual stream types separately."""
import asyncio
import json
import websockets

async def test_stream(name, url, duration=8):
    print(f"\n[TEST] {name}")
    print(f"  URL: {url}")
    try:
        async with websockets.connect(url) as ws:
            count = 0
            start = asyncio.get_event_loop().time()
            first_data = None
            while asyncio.get_event_loop().time() - start < duration:
                try:
                    msg = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    data = json.loads(msg)
                    count += 1
                    if count == 1:
                        if "data" in data:
                            first_data = data["data"]
                        else:
                            first_data = data
                except asyncio.TimeoutError:
                    continue
            print(f"  Messages in {duration}s: {count}")
            if first_data:
                print(f"  First msg keys: {list(first_data.keys())[:8]}")
                if "p" in first_data:
                    print(f"  Price={first_data['p']}, Qty={first_data['q']}, Symbol={first_data.get('s')}")
            else:
                print(f"  ⚠️ NO MESSAGES RECEIVED")
    except Exception as e:
        print(f"  ERROR: {e}")

async def main():
    base = "wss://fstream.binance.com"
    
    # Test each stream type separately
    await test_stream("aggTrade (single)", f"{base}/ws/btcusdt@aggTrade")
    await test_stream("kline_1m (single)", f"{base}/ws/btcusdt@kline_1m")
    await test_stream("depth20 (single)", f"{base}/ws/btcusdt@depth20@100ms")
    
    # Test combined
    await test_stream("combined (aggTrade + kline)", 
                      f"{base}/stream?streams=btcusdt@aggTrade/btcusdt@kline_1m")
    
    # Test combined with depth
    await test_stream("combined (all 3)", 
                      f"{base}/stream?streams=btcusdt@aggTrade/btcusdt@depth20@100ms/btcusdt@kline_1m")

asyncio.run(main())
