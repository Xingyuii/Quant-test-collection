import requests
import time

# 职位描述要求 "rate-limit aware ingestion systems"
# 这就是最简单的 "rate-limit aware"：我们只调用它一次。
def get_order_book_snapshot():
    """
    使用 REST API 获取一次性的订单簿“快照”。
    """
    try:
        # 1. 发出 GET 请求
        response = requests.get("https://api.binance.com/api/v3/depth?symbol=BTCUSDT&limit=1000")
        response.raise_for_status() # 如果请求失败 (例如 404, 500), 则抛出异常
        
        data = response.json()
        
        # 2. "bids" (买单), "asks" (卖单), "lastUpdateId" (重要：用于同步的序列号)
        print(f"成功获取快照, lastUpdateId: {data['lastUpdateId']}")
        return data['bids'], data['asks'], data['lastUpdateId']

    except requests.exceptions.RequestException as e:
        print(f"获取 REST 快照失败: {e}")
        return None, None, None
    
    import websockets
import json
import asyncio

async def subscribe_to_order_book_stream():
    """
    使用 WebSocket API 订阅实时的“差异”更新。
    """
    # 1. 这是 WebSocket 的地址 (wss://)
    url = "wss://stream.binance.com:9443/ws/btcusdt@depth"
    
    try:
        # 2. 建立一个持久连接
        async with websockets.connect(url) as ws:
            print("WebSocket 连接成功!")
            
            # 3. 持续接收交易所“推送”来的消息
            while True:
                message_json = await ws.recv()
                message_data = json.loads(message_json)
                
                # 消息会是这样的：{'e': 'depthUpdate', 'E': 167..., 's': 'BTCUSDT', 'U': 1, 'u': 2, 'b': [...], 'a': [...]}
                # 'U' = 此次更新的第一个序列号
                # 'u' = 此次更新的最后一个序列号
                # 'b'/'a' = 发生变化的买卖单
                print(f"收到 WebSocket 更新 (序列号: {message_data['u']})")
                
                # 在真实系统中，我们会把 message_data 放入一个队列 (Queue)
                # process_message(message_data) 
                
    except websockets.exceptions.ConnectionClosed as e:
        print(f"WebSocket 连接断开: {e}")
    except Exception as e:
        print(f"WebSocket 发生错误: {e}")


import asyncio
import requests
import websockets
import json

# --- (假设上面定义的 get_order_book_snapshot() 在这里) ---

# 我们在本地内存中维护的订单簿
local_order_book = {"bids": {}, "asks": {}}
# 一个临时的缓冲区，用于存放刚连接上时收到的消息
message_buffer = [] 
# 标志位
is_snapshot_loaded = False 

async def build_live_order_book():
    """
    这是 Quant Data Engineer 的核心工作：
    结合 REST 和 WebSocket 来构建一个高可靠性的实时数据管道。
    """
    global local_order_book, message_buffer, is_snapshot_loaded
    
    # --- 步骤 1: 获取 REST 快照 ---
    print("步骤 1: 正在通过 REST API 获取初始快照...")
    snapshot_bids, snapshot_asks, last_update_id = get_order_book_snapshot()
    
    if last_update_id is None:
        print("启动失败，无法获取快照。")
        return

    # 将快照数据存入我们的本地订单簿
    local_order_book["bids"] = {price: qty for price, qty in snapshot_bids}
    local_order_book["asks"] = {price: qty for price, qty in snapshot_asks}
    is_snapshot_loaded = True
    print(f"快照加载完毕。最后序列号为: {last_update_id}")

    # --- 步骤 2: 连接 WebSocket 数据流 ---
    url = "wss://stream.binance.com:9443/ws/btcusdt@depth"
    
    async with websockets.connect(url) as ws:
        print("步骤 2: WebSocket 已连接。开始接收数据流...")
        
        while True:
            message_json = await ws.recv()
            update_data = json.loads(message_json)
            
            # 'U' = 此次更新的第一个序列号
            # 'u' = 此次更新的最后一个序列号
            first_update_id = update_data['U']
            final_update_id = update_data['u']

            # --- 步骤 3: 关键的同步逻辑 ---
            
            # 3a. 在快照加载前，先把消息存入缓冲区
            if not is_snapshot_loaded:
                message_buffer.append(update_data)
                continue
                
            # 3b. 检查并处理缓冲区
            # 确保我们收到的第一个 WebSocket 消息的开始 (U) 必须小于等于
            # 快照的 ID (last_update_id) + 1，并且它的结束 (u) 必须大于
            # 快照的 ID (last_update_id) + 1。
            # (这是交易所 API 文档规定的标准同步流程)
            
            while message_buffer:
                msg = message_buffer.pop(0)
                if msg['u'] > last_update_id:
                    print(f"处理缓冲消息: {msg['u']}")
                    apply_update_to_book(msg) # 应用更新
                    last_update_id = msg['u'] # 更新我们的本地序列号

            # 3c. 处理实时消息
            # 丢弃所有旧的更新 (序列号小于等于我们快照的)
            if final_update_id <= last_update_id:
                continue

            # 检查是否有数据包丢失
            if first_update_id > last_update_id + 1:
                print(f"!!! 数据缺口! 本地ID: {last_update_id}, 消息ID: {first_update_id}。需要重建!")
                # 在此应触发系统重建 (重新执行步骤1)
                return 

            # --- 步骤 4: 应用更新 ---
            # print(f"应用实时更新: {final_update_id}")
            apply_update_to_book(update_data)
            last_update_id = final_update_id
            
            # 此刻, local_order_book 变量就是100%准确的实时订单簿
            # 我们可以把这个更新推送到 Kafka 或 ClickHouse
            # push_to_kafka(update_data)


def apply_update_to_book(update_data):
    """
    将 WebSocket 的“差异”更新应用到我们的本地订单簿上
    """
    global local_order_book
    for price, qty in update_data['b']: # 'b' for bids
        if qty == "0.00000000":
            local_order_book["bids"].pop(price, None) # 数量为0, 删除该价格
        else:
            local_order_book["bids"][price] = qty # 新增或更新
            
    for price, qty in update_data['a']: # 'a' for asks
        if qty == "0.00000000":
            local_order_book["asks"].pop(price, None)
        else:
            local_order_book["asks"][price] = qty

# 启动系统
# (在真实代码中, 你会用 asyncio.run(build_live_order_book()) 来运行)
asyncio.run(build_live_order_book())
