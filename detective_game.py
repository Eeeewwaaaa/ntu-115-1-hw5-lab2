import os
import re
import sys
import json
import random
import logging
import argparse

import openai
import tiktoken

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(funcName)s() - %(message)s",
    datefmt="%Y/%m/%d %H:%M:%S",
    level=logging.INFO,
)


def read_txt(file, write_log=False):
    if write_log:
        logger.info(f"Reading {file}")

    with open(file, "r", encoding="utf8") as f:
        text = f.read()

    if write_log:
        characters = len(text)
        logger.info(f"Read {characters:,} characters")
    return text


def write_txt(file, text, write_log=False):
    if write_log:
        characters = len(text)
        logger.info(f"Writing {characters:,} characters to {file}")

    with open(file, "w", encoding="utf8") as f:
        f.write(text)

    if write_log:
        logger.info("Written")
    return


def read_json(file, write_log=False):
    if write_log:
        logger.info(f"Reading {file}")

    with open(file, "r", encoding="utf8") as f:
        data = json.load(f)

    if write_log:
        objects = len(data)
        logger.info(f"Read {objects:,} objects")
    return data


def write_json(file, data, indent=None, write_log=False):
    if write_log:
        objects = len(data)
        logger.info(f"Writing {objects:,} objects to {file}")

    with open(file, "w", encoding="utf8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)

    if write_log:
        logger.info("Written")
    return


def parse_json_bool(text, key):
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            value = data.get(key)
            if isinstance(value, bool):
                return value
        except json.JSONDecodeError:
            pass
    logger.info(f"Cannot parse [{key}] from LLM output: {text!r}")
    return None


def parse_json_dict(text):
    match = re.search(r"\{.*?\}", text, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    logger.info(f"Cannot parse JSON dict from LLM output: {text!r}")
    return {}


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

class Config:
    def __init__(self, config_file):
        # 若傳入的是相對路徑，自動以程式所在資料夾為基準
        if not os.path.isabs(config_file):
            config_file = os.path.join(BASE_DIR, config_file)
        data = read_json(config_file)

        self.model = data["model"]
        self.static_dir = os.path.join(BASE_DIR, *data["static_dir"])
        self.state_dir = os.path.join(BASE_DIR, *data["state_dir"])
        self.output_dir = os.path.join(BASE_DIR, *data["output_dir"])

        os.makedirs(self.state_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        return


class GPT:
    def __init__(self, model):
        self.model = model
        try:
            self.tokenizer = tiktoken.encoding_for_model(self.model)
        except KeyError:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

        self.model_candidate_tokens = {
            "gpt-3.5-turbo": {
                "gpt-3.5-turbo": 4096,
                "gpt-3.5-turbo-16k": 16384,
            },
            "gpt-4": {
                "gpt-4": 8192,
                "gpt-4-32k": 32768,
            },
            "gpt-4o-mini": {
                "gpt-4o-mini": 128000,
            },
            "gpt-5-nano": {
                "gpt-5-nano": 400000,
            },
        }
        return

    def get_specific_tokens_model(self, text_in, out_tokens):
        in_token_list = self.tokenizer.encode(text_in)
        in_tokens = len(in_token_list)
        tokens = in_tokens + out_tokens

        for candidate, max_tokens in self.model_candidate_tokens.get(self.model, {}).items():
            if max_tokens >= tokens:
                break
        else:
            candidate = ""

        return in_tokens, candidate

    def run_gpt(self, text_in, out_tokens):
        in_tokens, specific_tokens_model = self.get_specific_tokens_model(text_in, out_tokens)
        if not specific_tokens_model:
            return ""

        logger.info("思考推演中，請稍候...")

        extra_args = {}
        if specific_tokens_model.startswith("gpt-5"):
            extra_args["reasoning_effort"] = "minimal"

        completion = openai.ChatCompletion.create(
            model=specific_tokens_model,
            n=1,
            max_completion_tokens=out_tokens,
            messages=[
                {"role": "user", "content": text_in},
            ],
            **extra_args,
        )

        text_out = completion.choices[0].message.content or ""
        return text_out.strip()


class State:
    def __init__(self, save_file=""):
        self.save_file = save_file

        self.log = ""
        self.searched_locations = []
        self.unlocked_secrets = []
        self.notebook = {
            "clues": {},
            "testimonies": [],
            "chat_history": {},
        }
        self.ended = False
        return

    def save(self):
        data = {
            "log": self.log,
            "searched_locations": self.searched_locations,
            "unlocked_secrets": self.unlocked_secrets,
            "notebook": self.notebook,
            "ended": self.ended,
        }
        write_json(self.save_file, data, indent=2)
        return

    def load(self):
        data = read_json(self.save_file)
        self.log = data.get("log", "")
        self.searched_locations = data.get("searched_locations", [])
        self.unlocked_secrets = data.get("unlocked_secrets", [])
        self.notebook = data.get(
            "notebook",
            {"clues": {}, "testimonies": [], "chat_history": {}},
        )
        self.ended = data.get("ended", False)
        return


class Game:
    def __init__(self, config):
        self.static_dir = config.static_dir
        self.state_dir = config.state_dir
        self.output_dir = config.output_dir
        self.summary_file = ""
        self.gpt = GPT(config.model)
        self.gpt4 = GPT(config.model)

        self.user_prompt_to_text = {}
        self.max_saves = 4
        self.state = State()

        self.action_to_text = {
            "exit": "暫停調查（離開遊戲）",
            "watch_notebook": "翻閱筆記",
            "search_location": "搜查現場",
            "interrogate": "詢問嫌疑人",
            "think": "整理思緒（推敲案情）",
            "accuse": "召集眾人：指認犯人",
        }

        # 載入劇情提示文字
        user_prompt_dir = os.path.join(self.static_dir, "user_prompt")
        for filename in sorted(os.listdir(user_prompt_dir)):
            if filename.endswith(".txt"):
                prompt_key = filename[:-4]
                self.user_prompt_to_text[prompt_key] = read_txt(
                    os.path.join(user_prompt_dir, filename)
                )

        # 載入場景與物證資料
        self.location_data = {}
        location_dir = os.path.join(self.static_dir, "locations")
        for filename in sorted(os.listdir(location_dir)):
            if filename.endswith(".json"):
                loc_data = read_json(os.path.join(location_dir, filename))
                loc_id = loc_data.get("id", filename[:-5])
                self.location_data[loc_id] = loc_data

        # 載入嫌疑人資料
        self.suspect_data = {}
        suspect_dir = os.path.join(self.static_dir, "suspects")
        for filename in sorted(os.listdir(suspect_dir)):
            if filename.endswith(".json"):
                sus_data = read_json(os.path.join(suspect_dir, filename))
                sus_id = sus_data.get("id", filename[:-5])
                self.suspect_data[sus_id] = sus_data

        # 載入案件真相（僅供指認結案判定使用，絕不傳入審訊與思緒推敲）
        self.case_truth = read_json(os.path.join(self.static_dir, "case_truth.json"))
        return
    
    def play_narrative(self, text, end_prompt="開始調查（按換行繼續）... "):
        """將長文依空白行分段顯示，支援逐段按 Enter 繼續或輸入 s 跳過"""
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        total = len(paragraphs)

        for i, para in enumerate(paragraphs, 1):
            print(f"\n{para}")
            if i < total:
                choice = input(f"\n[{i}/{total}]（按 Enter 繼續，輸入 s 跳過）... ").strip().lower()
                if choice in ("s", "skip"):
                    print("\n（已跳過剩餘開場介紹）")
                    break
            else:
                input(f"\n[{i}/{total}] {end_prompt}")
        return

    def run_start(self):
        # 選擇新遊戲或讀檔
        user_prompt = self.user_prompt_to_text["start"]
        while True:
            text_in = input(user_prompt).strip()
            if text_in == "1":
                start_type = "new"
                break
            elif text_in == "2":
                start_type = "load"
                break

        # 檢查存檔欄位狀態
        save_list_text = "\n調查檔案列表：\n"
        saveid_to_exist = {}
        for i in range(self.max_saves):
            save_id = str(i + 1)
            save_file = os.path.join(self.state_dir, f"save_{save_id}.json")
            if os.path.exists(save_file):
                saveid_to_exist[save_id] = True
                save_list_text += f"({save_id}) 舊有紀錄\n"
            else:
                saveid_to_exist[save_id] = False
                save_list_text += f"({save_id}) 空白檔案\n"

        # 選擇存檔欄位（必須先確認欄位並 break，才能建立對應存檔路徑）
        user_prompt = f"{save_list_text}\n使用存檔欄位： "
        while True:
            text_in = input(user_prompt).strip()
            if start_type == "new":
                if text_in in saveid_to_exist:
                    use_save_id = text_in
                    break
            else:
                if saveid_to_exist.get(text_in, False):
                    use_save_id = text_in
                    break

        # 初始化遊戲狀態（綁定 save_file 路徑）
        self.summary_file = os.path.join(self.output_dir, f"summary_{use_save_id}.txt")
        use_save_file = os.path.join(self.state_dir, f"save_{use_save_id}.json")
        self.state = State(use_save_file)

        if start_type == "new":
            opening_text = self.user_prompt_to_text["opening"]
            self.play_narrative(opening_text)            
            # 插入簡單操作說明（僅顯示給玩家看，不寫入 self.state.log）
            tutorial_text = (
                "\n================ 調查操作指南 ================\n"
                "1. 【搜查現場】：前往各區域尋找物證，線索會自動記錄在筆記本中。\n"
                "2. 【詢問嫌疑人】：先透過「自由提問」打探口風，再用「出示證物」戳破謊言。\n"
                "3. 【整理思緒】：隨時檢視現有線索的矛盾點，或驗證自己的破案假設。\n"
                "4. 【指認犯人】：掌握完整手法與動機後召集眾人對質（推論有誤會遭到反駁）。\n"
                "=============================================="
            )
            input(f"{tutorial_text}\n\n準備就緒，開始調查（按換行繼續）... ")
            # 無論玩家是否跳過顯示，仍將完整背景寫入 log，確保最終結案報告書資訊完整
            self.state.log += f"{opening_text}\n"
            self.state.save()
        else:
            self.state.load()
            if self.state.ended:
                input("\n此存檔的案件已經偵破結案！你仍可翻閱筆記或回顧。\n（按換行繼續）... ")

        self.run_loop()
        return

    def get_action(self):
        action_list = [
            "exit",
            "watch_notebook",
        ]

        if len(self.state.searched_locations) < len(self.location_data):
            action_list.append("search_location")

        if self.suspect_data:
            action_list.append("interrogate")

        has_info = bool(
            self.state.notebook.get("clues") or self.state.notebook.get("testimonies")
        )
        if has_info:
            action_list.append("think")
            if not self.state.ended:
                action_list.append("accuse")

        action_list_text = "\n行動列表：\n"
        actionid_to_action = {}
        for i, action in enumerate(action_list):
            action_id = str(i)
            actionid_to_action[action_id] = action
            action_list_text += f"({action_id}) {self.action_to_text[action]}\n"

        user_prompt = f"{action_list_text}\n選擇下一步： "
        while True:
            text_in = input(user_prompt).strip()
            if text_in in actionid_to_action:
                return actionid_to_action[text_in]

    def run_loop(self):
        while True:
            action = self.get_action()

            if action == "exit":
                break
            elif action == "watch_notebook":
                self.do_watch_notebook()
            elif action == "search_location":
                self.do_search_location()
            elif action == "interrogate":
                self.do_interrogate()
            elif action == "think":
                self.do_think()
            elif action == "accuse":
                self.do_accuse()
                if self.state.ended:
                    break

        return

    def do_watch_notebook(self):
        output = ["\n================ 偵查筆記 ================"]

        output.append("\n【相關人員與公開說詞】")
        for sus in self.suspect_data.values():
            output.append(
                f"- {sus['name']}（{sus['role']}）\n"
                f"  特徵：{sus['appearance']}\n"
                f"  說詞：{sus['public_alibi']}"
            )

        output.append("\n【已蒐集的物證】")
        clues = self.state.notebook.get("clues", {})
        if clues:
            for cdata in clues.values():
                loc_label = f"（發現於：{cdata['location']}）" if cdata.get("location") else ""
                output.append(f"- {cdata['name']}{loc_label}：{cdata['description']}")
        else:
            output.append("  （尚未發現任何物證）")

        output.append("\n【關鍵供詞】")
        testimonies = self.state.notebook.get("testimonies", [])
        if testimonies:
            for t in testimonies:
                output.append(f"- {t}")
        else:
            output.append("  （尚未取得任何突破性供詞）")

        output.append("==========================================")
        input("\n".join(output) + "\n\n（按換行繼續）... ")
        return

    def do_search_location(self):
        clues_dict = self.state.notebook.setdefault("clues", {})

        # 篩選出「尚未徹底搜空」的區域
        unsearched = [
            loc_id
            for loc_id in self.location_data
            if loc_id not in self.state.searched_locations
        ]
        if not unsearched:
            input("\n所有區域都已經徹底搜查過了。\n\n（按換行繼續）... ")
            return

        prompt = "\n=== 選擇要搜查的區域 ===\n"
        idx_to_locid = {}
        for i, loc_id in enumerate(unsearched, 1):
            idx = str(i)
            idx_to_locid[idx] = loc_id
            loc = self.location_data[loc_id]

            has_visited = f"華生前往【{loc['name']}】" in self.state.log
            status_tag = "（曾搜查過，似乎仍有遺漏）" if has_visited else "（尚未搜查）"
            prompt += f"({idx}) {loc['name']} {status_tag}\n"
        prompt += "(0) 返回上一步\n\n前往搜查： "

        while True:
            choice = input(prompt).strip()
            if choice == "0":
                return
            if choice in idx_to_locid:
                use_loc_id = idx_to_locid[choice]
                break

        loc = self.location_data[use_loc_id]
        loc_name = loc["name"]

        # 過濾出該區域「還沒被發現」的剩餘線索
        remaining_clues = [
            c for c in loc.get("clues", [])
            if c["clue_id"] not in clues_dict
        ]

        is_first_visit = f"華生前往【{loc_name}】" not in self.state.log
        found_lines = [f"\n華生前往【{loc_name}】進行搜查。"]
        if is_first_visit:
            found_lines.append(f"現場狀況：{loc['description']}")
            self.state.log += f"\n華生前往【{loc_name}】進行搜查。\n現場狀況：{loc['description']}\n"
        else:
            self.state.log += f"\n華生再次回到【{loc_name}】仔細翻找。\n"

        if remaining_clues:
            target_clue = random.choice(remaining_clues)
            prob = float(target_clue.get("probability", 1.0))

            if random.random() <= prob:
                cid = target_clue["clue_id"]
                clues_dict[cid] = {
                    "name": target_clue["name"],
                    "description": target_clue["description"],
                    "location": loc_name,
                }
                line = f"★ 發現線索【{target_clue['name']}】：{target_clue['description']}"
                found_lines.append(f"\n{line}")
                self.state.log += f"{line}\n"

                if len(remaining_clues) == 1:
                    self.state.searched_locations.append(use_loc_id)
                    found_lines.append("\n【搜查完畢】此區域的所有線索皆已蒐集完成。")
                else:
                    found_lines.append("\n【搜查進度】此區域似乎仍有未發現的線索，之後可再次搜查。")
            else:
                default_misses = [
                    "你仔細翻找了周圍的角落與縫隙，但暫時沒有發現任何可疑之處。",
                    "你檢查了幾處可能藏匿物品的地方，卻沒有找到有價值的線索。",
                ]
                miss_msg = target_clue.get("fail_text") or random.choice(default_misses)
                found_lines.append(f"\n{miss_msg}")
                found_lines.append("\n【搜查進度】本次搜尋暫無所獲，但此區域似乎仍藏有線索，之後可再次搜查。")
                self.state.log += f"（在{loc_name}搜查一番後暫無所獲）\n"
        else:
            self.state.searched_locations.append(use_loc_id)
            found_lines.append("\n【搜查完畢】仔細檢查後，此區域並沒有任何可疑物證。")
        # 檢查是否所有區域都已徹底搜空
        if len(self.state.searched_locations) >= len(self.location_data):
            found_lines.append(
                "\n【調查進度提示】你已經徹底搜查完所有區域，現場不會再有新物證了！"
                "\n（行動選單將不再顯示「搜查現場」，請專注於詢問嫌疑人或整理思緒。）"
            )

        self.state.save()
        input("\n".join(found_lines) + "\n\n（按換行繼續）... ")
        return

    def _format_field_lines(self, raw_value):
        """將 JSON 中的 list 或 str 欄位統一格式化為條列文字"""
        if isinstance(raw_value, list):
            return "\n".join(f"- {item}" for item in raw_value if str(item).strip()) or "無"
        return str(raw_value).strip() or "無"

    def _build_suspect_persona(self, suspect):
        """組裝嫌疑人的完整角色扮演設定（含語氣指引、公開知識、隱藏圓謊邏輯與已承認事實）"""
        guidelines_text = self._format_field_lines(suspect.get("speech_guidelines", []))
        bg_text = self._format_field_lines(suspect.get("background_knowledge", []))
        hidden_text = self._format_field_lines(suspect.get("hidden_knowledge", []))

        unlocked_info = [
            sec["content"]
            for sec in suspect.get("secrets", [])
            if sec["secret_id"] in self.state.unlocked_secrets
        ]
        unlocked_text = "\n".join(f"- {s}" for s in unlocked_info) if unlocked_info else "無"

        persona = (
            f"【基本設定】姓名：{suspect['name']}｜身分：{suspect['role']}｜性格：{suspect['personality']}\n"
            f"【說話風格與行為反應指引】\n{guidelines_text}\n"
            f"【公開說詞（不在場證明）】{suspect['public_alibi']}\n"
            f"【可分享的背景知識與日常觀察】\n{bg_text}\n"
            f"【你內心隱瞞的實情與圓謊邏輯（最高機密）】\n{hidden_text}\n"
            f"【你已經被迫承認的供詞】\n{unlocked_text}"
        )
        return persona

    def do_interrogate(self):
        user_prompt = "\n=== 詢問嫌疑人 ===\n"
        suspectid_to_id = {}
        for i, (sus_id, data) in enumerate(self.suspect_data.items(), 1):
            idx = str(i)
            suspectid_to_id[idx] = sus_id
            user_prompt += f"({idx}) {data['name']}（{data['role']}）\n"
        user_prompt += "(0) 返回上一步\n\n選擇詢問對象： "

        while True:
            text_in = input(user_prompt).strip()
            if text_in == "0":
                return
            if text_in in suspectid_to_id:
                sus_id = suspectid_to_id[text_in]
                break

        suspect = self.suspect_data[sus_id]
        sus_name = suspect["name"]
        self.state.log += f"\n華生找上{sus_name}進行問話。\n"

        while True:
            clues_dict = self.state.notebook.get("clues", {})
            menu_prompt = (
                f"\n--- 正在與【{sus_name}】對話 ---\n"
                f"外觀特徵：{suspect['appearance']}\n"
                f"(1) 自由提問\n"
            )
            if clues_dict:
                menu_prompt += "(2) 出示物證追問\n"
            menu_prompt += "(0) 結束對話\n\n華生決定： "

            action = input(menu_prompt).strip()
            if action == "0":
                break
            elif action == "1":
                self._ask_free(sus_id)
            elif action == "2" and clues_dict:
                self._present_evidence(sus_id)

        self.state.save()
        return

    def _ask_free(self, sus_id):
        suspect = self.suspect_data[sus_id]
        sus_name = suspect["name"]

        question = input(f"\n你想問{sus_name}什麼？（至少輸入 2 個字）： ").strip()
        if len(question) < 2:
            print("問題太短，對方沒有聽清楚。")
            return

        history = self.state.notebook.setdefault("chat_history", {}).setdefault(sus_id, [])
        q_log = f"華生問{sus_name}：「{question}」"

        # 1. 檢查是否有「無須物證、僅靠前置秘密＋口頭追問」即可解鎖的秘密
        verbal_secret = None
        for sec in suspect.get("secrets", []):
            if sec["secret_id"] in self.state.unlocked_secrets:
                continue
            

            req_sec = sec.get("requires_secret")
            if not req_sec:
                continue
            req_list = [req_sec] if isinstance(req_sec, str) else req_sec
            if all(r in self.state.unlocked_secrets for r in req_list):
                # 讓 AI 判斷玩家的追問是否有觸及該秘密的核心疑點
                eval_prompt = (
                    f"嫌疑人：{sus_name}（{suspect['role']}）\n"
                    f"嫌疑人隱藏的假證詞：{sec['content']}\n"
                    f"華生的口頭追問：{question}\n\n"
                    f"判斷華生的追問是否有針對「上述假證詞的相關疑點」進行逼問"
                    f"（只要問題方向正確、有追問到相關點即算成功；若是閒聊或無關問題則算失敗）。\n"
                    f"只輸出 JSON，格式為 {{\"hit\": true}} 或 {{\"hit\": false}}，不要其他文字。"
                )
                eval_out = self.gpt.run_gpt(eval_prompt, 80)
                if parse_json_bool(eval_out, "hit") is True:
                    verbal_secret = sec
                    break

        # 2. 若口頭追問成功擊破秘密，直接解鎖並寫入筆記本
        if verbal_secret:
            self.state.unlocked_secrets.append(verbal_secret["secret_id"])
            testimony = f"【{sus_name}的關鍵供詞】{verbal_secret['content']}"
            self.state.notebook.setdefault("testimonies", []).append(testimony)

            react_prompt = (
                f"你正在扮演推理故事中的嫌疑人「{sus_name}」（性格：{suspect['personality']}）。\n"
                f"華生緊抓著先前的供詞不放，繼續追問：「{question}」。\n"
                f"你被迫進一步承認以下證詞：{verbal_secret['content']}\n"
                f"請演出你動搖並說出這段真相的反應（最多 4 句話，第一人稱，不要旁白）。"
            )
            reply = self.gpt.run_gpt(react_prompt, 250)
            if not reply:
                reply = f"{verbal_secret['content']}"

            a_log = f"{sus_name}神色動搖：「{reply}」"
            history.extend([q_log, a_log])
            self.state.log += f"{q_log}\n{a_log}\n（口頭追問解鎖關鍵供詞：{verbal_secret['content']}）\n"

            print(f"\n{a_log}")
            input(f"\n★ 偵查筆記已更新，取得關鍵供詞：\n{testimony}\n\n（按換行繼續）... ")
            return

        # 3. 若未觸發新秘密，則照常進行一般角色扮演回答
        persona_text = self._build_suspect_persona(suspect)
        recent_history = "\n".join(history[-6:]) if history else "無"

        gpt_in = (
            f"你正在扮演推理故事中的嫌疑人，請完全以第一人稱口吻回答華生的問題。\n\n"
            f"{persona_text}\n\n"
            f"【近期對話紀錄】\n{recent_history}\n\n"
            f"嚴格規則：\n"
            f"1. 說話語氣與情緒轉折必須嚴格遵守【說話風格與行為反應指引】。\n"
            f"2. 【你內心隱瞞的實情與圓謊邏輯】僅供你掌握真實情況、確保藉口前後一致，絕對不可直接承認或主動洩漏（除非該內容已出現在【你已經被迫承認的供詞】中）。\n"
            f"3. 當華生問到相關人事物時，可自然運用【可分享的背景知識】回答；若問題超出認知範圍，請依性格合理推託。\n"
            f"4. 回答精簡自然，最多使用 3 句話，不要加引號或旁白。\n\n"
            f"華生問：{question}"
        )

        reply = self.gpt.run_gpt(gpt_in, 200)
        if not reply:
            reply = "我該說的都已經說了，沒有其他好補充的。"

        a_log = f"{sus_name}回答：「{reply}」"
        history.extend([q_log, a_log])
        self.state.log += f"{q_log}\n{a_log}\n"

        input(f"\n{a_log}\n\n（按換行繼續）... ")
        return
    
    def _present_evidence(self, sus_id):
        suspect = self.suspect_data[sus_id]
        sus_name = suspect["name"]
        clues_dict = self.state.notebook.get("clues", {})

        prompt = "\n=== 選擇要出示的物證 ===\n"
        idx_to_clueid = {}
        for i, (cid, cdata) in enumerate(clues_dict.items(), 1):
            idx = str(i)
            idx_to_clueid[idx] = cid
            prompt += f"({idx}) {cdata['name']}：{cdata['description']}\n"
        prompt += "(0) 取消\n\n出示物證編號： "

        while True:
            choice = input(prompt).strip()
            if choice == "0":
                return
            if choice in idx_to_clueid:
                clue_id = idx_to_clueid[choice]
                break

        clue = clues_dict[clue_id]
        confront_text = input(f"\n你拿出【{clue['name']}】，想怎麼質問{sus_name}？\n> ").strip()
        if not confront_text:
            confront_text = f"你怎麼解釋這個{clue['name']}？"

        # 檢查該證物是否能觸發此嫌疑人尚未解鎖的秘密（且滿足前置秘密條件）
        matched_secret = None
        for sec in suspect.get("secrets", []):
            if sec["secret_id"] not in self.state.unlocked_secrets:
                req_sec = sec.get("requires_secret")
                if req_sec and req_sec not in self.state.unlocked_secrets:
                    continue  # 前置秘密還沒解鎖，暫時裝傻不觸發此秘密
                if clue_id in sec.get("trigger_clues", []):
                    matched_secret = sec
                    break

        is_hit = False
        sec_type = "confession"
        if matched_secret:
            sec_type = matched_secret.get("type", "confession")

            if sec_type == "witness":
                eval_prompt = (
                    f"證物名稱：{clue['name']}（{clue['description']}）\n"
                    f"證人看到證物後會想起的記憶：{matched_secret['content']}\n"
                    f"華生出示證物時的詢問：{confront_text}\n\n"
                    f"判斷華生是否有向證人展示該證物並詢問相關線索、是否見過此物或請對方幫忙辨認"
                    f"（只要問題合理相關即算成功，只有完全亂打字或無關才算失敗）。\n"
                    f"只輸出 JSON，格式為 {{\"hit\": true}} 或 {{\"hit\": false}}，不要其他文字。"
                )
            else:
                eval_prompt = (
                    f"當前出示的證物：{clue['name']}（{clue['description']}）\n"
                    f"嫌疑人的公開說詞：{suspect['public_alibi']}\n"
                    f"嫌疑人隱藏的秘密：{matched_secret['content']}\n"
                    f"偵探出示此證物時的質問：{confront_text}\n\n"
                    f"評分規則：\n"
                    f"1. 只要華生的質問有針對「當前出示的證物」提出合理懷疑、指出與說詞的矛盾，或要求對方解釋該證物為何出現，即算成功（{{\"hit\": true}}）。\n"
                    f"2. 不需要求華生在問題中把整個隱藏秘密的全貌都講出來。\n"
                    f"3. 只有在偵探完全亂打字、答非所問，或毫無邏輯關聯時才算失敗（{{\"hit\": false}}）。\n"
                    f"只輸出 JSON，格式為 {{\"hit\": true}} 或 {{\"hit\": false}}，不要其他文字。"
                )

            eval_out = self.gpt.run_gpt(eval_prompt, 80)
            is_hit = parse_json_bool(eval_out, "hit") is True

        history = self.state.notebook.setdefault("chat_history", {}).setdefault(sus_id, [])
        q_log = f"華生出示【{clue['name']}】詢問{sus_name}：「{confront_text}」"

        if is_hit and matched_secret:
            self.state.unlocked_secrets.append(matched_secret["secret_id"])

            if sec_type == "witness":
                testimony = f"【{sus_name}的目擊證詞】{matched_secret['content']}"
                react_prompt = (
                    f"你正在扮演推理故事中的證人「{sus_name}」（性格：{suspect['personality']}）。\n"
                    f"華生剛拿出「{clue['name']}」給你看並詢問：「{confront_text}」。\n"
                    f"你看到這件物品後突然想起了：{matched_secret['content']}\n"
                    f"請演出你認出物品、回想起這段經歷並主動告訴華生的反應（最多 4 句話，第一人稱，不要旁白）。"
                )
                reply = self.gpt.run_gpt(react_prompt, 250)
                if not reply:
                    reply = f"咦，這個東西……我想起來了！{matched_secret['content']}"
                a_log = f"{sus_name}恍然大悟：「{reply}」"
            else:
                testimony = f"【{sus_name}的關鍵供詞】{matched_secret['content']}"
                react_prompt = (
                    f"你正在扮演嫌疑人「{sus_name}」（性格：{suspect['personality']}）。\n"
                    f"華生剛拿出「{clue['name']}」質問你：「{confront_text}」。\n"
                    f"你的說詞被戳破了，你必須被迫承認以下事實：{matched_secret['content']}\n"
                    f"請演出你動搖並說出這段真相的反應（最多 4 句話，第一人稱，不要旁白）。"
                )
                reply = self.gpt.run_gpt(react_prompt, 250)
                if not reply:
                    reply = f"……好吧，既然你都問到這地步了，我承認：{matched_secret['content']}"
                a_log = f"{sus_name}神色動搖：「{reply}」"

            self.state.notebook.setdefault("testimonies", []).append(testimony)
            history.extend([q_log, a_log])
            self.state.log += f"{q_log}\n{a_log}\n（解鎖證詞：{matched_secret['content']}）\n"

            print(f"\n{a_log}")
            input(f"\n★ 偵查筆記已更新：\n{testimony}\n\n（按換行繼續）... ")
        
        else:
            persona_text = self._build_suspect_persona(suspect)

            deflect_prompt = (
                f"你正在扮演推理故事中的角色，請以第一人稱回應。\n\n"
                f"{persona_text}\n\n"
                f"華生拿出「{clue['name']}（{clue['description']}）」質問你：「{confront_text}」。\n"
                f"這個證物並沒有問出關鍵。請依照【說話風格與行為反應指引】與【圓謊邏輯】，"
                f"用合理的藉口推託、否認，或僅就【可分享的背景知識】發表看法；絕不可承認未解鎖的秘密"
                f"（最多 3 句話，不要旁白）。"
            )
            reply = self.gpt.run_gpt(deflect_prompt, 200)
            if not reply:
                reply = "這東西跟我有什麼關係？你憑這個就想懷疑我未免太牽強了。"

            a_log = f"{sus_name}平靜地回應：「{reply}」"
            history.extend([q_log, a_log])
            self.state.log += f"{q_log}\n{a_log}\n"

            input(f"\n{a_log}\n\n（按換行繼續）... ")

        return

    def do_think(self):
        clues = self.state.notebook.get("clues", {})
        testimonies = self.state.notebook.get("testimonies", [])

        if not clues and not testimonies:
            input("\n你翻開空白的筆記本，目前手頭上還沒有任何線索，得先去現場搜查或找人問話。\n\n（按換行繼續）... ")
            return

        context = self._build_deduction_context()

        gpt_in = (
            f"你正在撰寫一位敏銳偵探的「內心獨白」。請完全根據以下『筆記本裡已記錄的線索』，"
            f"以第一人稱（「我」）整理思路，發想目前的矛盾點與可能的案情走向。\n\n"
            f"{context}\n\n"
            f"撰寫規則：\n"
            f"1. 只能依據筆記本現有情報推敲，絕不可憑空捏造未發現的證據，也不要直接下定論宣判真兇。\n"
            f"2. 點出目前「物證」與「人物說詞／外觀」之間兜不攏的地方，並發想 2 到 3 個值得追查的方向或可能性。\n"
            f"3. 用條列式呈現思緒，語氣冷靜、帶有推理小說的思考感，不要加開場白或結語。"
        )

        thoughts = self.gpt.run_gpt(gpt_in, 500)
        if not thoughts:
            thoughts = "線索還太零碎，暫時理不出頭緒，看來需要更多物證或證詞。"

        self.state.log += f"\n[整理思緒]\n{thoughts}\n"
        self.state.save()
        input(f"\n【腦海中的推敲】\n{thoughts}\n\n（按換行繼續）... ")
        return

    def _build_deduction_context(self):
        """彙整目前已知情報（嚴格排除未解鎖的 secrets 與 case_truth，供整理思緒與指認反駁共用）"""
        suspect_lines = [
            f"- {d['name']}（{d['role']}）：外觀「{d['appearance']}」；說詞「{d['public_alibi']}」"
            for d in self.suspect_data.values()
        ]
        clues = self.state.notebook.get("clues", {})
        clue_lines = [
            f"- {c['name']}（發現於{c.get('location', '現場')}）：{c['description']}"
            for c in clues.values()
        ]
        testimonies = self.state.notebook.get("testimonies", [])
        testimony_lines = [f"- {t}" for t in testimonies]

        return (
            f"【已知人物與說詞】\n" + ("\n".join(suspect_lines) or "無") + "\n\n"
            f"【已蒐集的物證】\n" + ("\n".join(clue_lines) or "無") + "\n\n"
            f"【已問出的關鍵供詞】\n" + ("\n".join(testimony_lines) or "無")
        )

    def do_accuse(self):
        print("\n=== 召集眾人：指認犯人 ===")
        suspect_ids = list(self.suspect_data.keys())
        for i, sid in enumerate(suspect_ids, 1):
            print(f"({i}) {self.suspect_data[sid]['name']}（{self.suspect_data[sid]['role']}）")
        print("(0) 還沒想好，先退回繼續調查")

        while True:
            choice = input("\n你決定指認誰是犯人： ").strip()
            if choice == "0":
                return
            if choice.isdigit() and 1 <= int(choice) <= len(suspect_ids):
                accused_id = suspect_ids[int(choice) - 1]
                break

        accused = self.suspect_data[accused_id]
        accused_name = accused["name"]

        player_reasoning = input(
            f"\n你指向了【{accused_name}】，請陳述你的完整推理（包含作案手法、動機，以及你發現的真相）：\n> "
        ).strip()
        if len(player_reasoning) < 5:
            print("你的指控太過空泛，眾人面面相覷。你決定先整理好說詞再來。")
            return

        self.state.log += f"\n華生指認了{accused_name}，推論如下：{player_reasoning}\n"
        known_context = self._build_deduction_context()

        # 情況 A：指認錯對象 -> 無辜者比對現有物證與不在場證明，當場點出不合理之處
        if accused_id != self.case_truth["culprit_id"]:
            unlocked_info = [
                sec["content"]
                for sec in accused.get("secrets", [])
                if sec["secret_id"] in self.state.unlocked_secrets
            ]
            unlocked_text = "；".join(unlocked_info) if unlocked_info else "無"

            rebuttal_prompt = (
                f"你正在扮演推理故事中的無辜嫌疑人「{accused_name}」（身分：{accused['role']}，性格：{accused['personality']}）。\n"
                f"你的不在場證明：{accused['public_alibi']}\n"
                f"你已承認的其他事實：{unlocked_text}\n\n"
                f"【現場目前已公開的物證與情報】\n{known_context}\n\n"
                f"華生剛當眾指認你是犯人，並提出以下推論：\n「{player_reasoning}」\n\n"
                f"事實上你並不是犯人！請依照你的人設，直接指出華生推論中「不合理、與物證／時間線矛盾、或缺乏證據」的地方進行有力反駁"
                f"（最多 4 句話，第一人稱，不要旁白）。"
            )
            rebuttal = self.gpt.run_gpt(rebuttal_prompt, 300)
            if not rebuttal:
                rebuttal = f"荒唐！{accused['public_alibi']}，而且你說的手法與現場物證根本對不上，拿不出證據就別亂扣帽子！"

            log_msg = f"{accused_name}冷笑一聲反駁道：「{rebuttal}」"
            self.state.log += f"{log_msg}\n（指認失敗，遭到反駁，調查繼續）\n"
            self.state.save()
            input(f"\n【指認遭到反駁！】\n{log_msg}\n\n看來你的推理存在破綻，只能先退一步繼續調查了。\n（按換行繼續）... ")
            return

        # 情況 B：指認對人 -> 同時評分是否過關，並萃取出推論中的具體邏輯破綻（flaws）
        deep_truth = self.case_truth.get("deep_truth", {})
        deep_desc = deep_truth.get("description", "無額外隱藏黑幕")

        eval_prompt = (
            f"案件官方真相：\n"
            f"- 作案手法：{self.case_truth['method']}\n"
            f"- 犯案動機：{self.case_truth['motive']}\n"
            f"- 深層真相：{deep_desc}\n\n"
            f"目前已發現的情報：\n{known_context}\n\n"
            f"玩家的推理陳述：\n{player_reasoning}\n\n"
            f"請嚴格比對玩家的推理是否符合官方真相（同義改寫可接受，但核心關鍵必須答對，不能胡亂猜測）：\n"
            f"1. method_correct：是否說對了關鍵作案手法與工具／路徑？\n"
            f"2. motive_correct：是否說對了犯案動機？\n"
            f"3. deep_truth_correct：是否進一步揭露了背後的「深層真相」？\n"
            f"4. flaws：若 method_correct 或 motive_correct 為 false，請用 1 到 2 句話客觀指出玩家推論中「哪裡不合理、與物證矛盾或缺乏證據」（絕不可洩漏官方真相答案）；若兩者皆為 true 則填空字串。\n"
            f"只輸出 JSON，格式為："
            f"{{\"method_correct\": true/false, \"motive_correct\": true/false, \"deep_truth_correct\": true/false, \"flaws\": \"...\"}}"
        )
        eval_out = self.gpt4.run_gpt(eval_prompt, 250)
        result = parse_json_dict(eval_out)

        method_ok = result.get("method_correct") is True
        motive_ok = result.get("motive_correct") is True
        deep_ok = result.get("deep_truth_correct") is True
        flaws = result.get("flaws", "").strip()

        # 情況 B-1：抓對人但推論有漏洞 -> 真犯人拿著 flaws 的不合理處反駁，遊戲不結束
        if not (method_ok and motive_ok):
            if not flaws:
                flaws = "在作案手法與犯案動機上缺乏具體物證支撐，時間點也說不通。"

            rebuttal_prompt = (
                f"你正在扮演推理故事中的犯人「{accused_name}」（性格：{accused['personality']}）。\n"
                f"你的表面說詞是：{accused['public_alibi']}\n"
                f"華生（偵探）指認你是犯人，並提出以下推論：\n「{player_reasoning}」\n\n"
                f"華生的推理存在以下明顯漏洞與不合理處：\n【{flaws}】\n\n"
                f"請保持鎮定，針對上述【不合理處】逐點反駁與狡辯，質問華生為何在沒有證據的情況下妄下定論。\n"
                f"嚴格警告：絕對不能認罪，也絕對不能在反駁中暗示或洩漏真正的手法與動機！（最多 4 句話，第一人稱，不要旁白）。"
            )
            rebuttal = self.gpt.run_gpt(rebuttal_prompt, 300)
            if not rebuttal:
                rebuttal = f"空口無憑就想把罪名推到我頭上？{flaws}，這根本站不住腳！"

            log_msg = f"{accused_name}神色不改地反駁：「{rebuttal}」"
            self.state.log += f"{log_msg}\n（推論存在不合理處：{flaws}）\n"
            self.state.save()
            input(f"\n【推論遭到反駁！】\n{log_msg}\n\n對方的反駁指出了你推理中的漏洞，看來還需要更無懈可擊的推論才行。\n（按換行繼續）... ")
            return

        # 情況 B-2：手法與動機完全說通 -> 觸發正式結案！
        req_secret = deep_truth.get("required_secret_id", "")
        has_secret = (not req_secret) or (req_secret in self.state.unlocked_secrets)

# 判斷觸發哪一種結局（未來若要擴充第 3 種結局，只需在此新增條件並建立對應 .txt）
        ending_txt_keys = [
            k[7:] for k in self.user_prompt_to_text if k.startswith("ending_")
        ]
        if deep_ok and has_secret and ("true" in ending_txt_keys or "true" in self.case_truth.get("endings", {})):
            ending_key = "true"
        else:
            ending_key = "good"

# 優先讀取 user_prompt/ending_{ending_key}.txt，若無則退回讀取 case_truth.json
        ending_text = self.user_prompt_to_text.get(f"ending_{ending_key}")
        if not ending_text:
            ending_text = self.case_truth.get("endings", {}).get(
                ending_key, "在鐵證面前，犯人終於低頭認罪，案件順利偵破。"
            )

        print(f"\n【案件偵破：{ending_key.upper()} ENDING】")
        # 1. 逐段播放你親自撰寫的結局故事（支援按 Enter 繼續或輸入 s 跳過）
        self.play_narrative(ending_text, end_prompt="按換行生成最終案件報告書... ")

        # 2. 將預寫結局寫入完整紀錄，讓後續 AI 總結時能涵蓋結局走向
        self.state.log += f"\n[最終結局：{ending_key}]\n{ending_text}\n"
        self.generate_case_report(ending_key)
        self.state.ended = True
        self.state.save()
        return
    
    def generate_case_report(self, ending_key):
        story = re.sub(r"\n+", "\n", self.state.log).strip()
        ending_label = "真結局（完全揭開深層黑幕）" if ending_key == "true" else "好結局（成功抓獲犯人）"

        # 第一階段：將完整調查紀錄濃縮成一篇案件報告書
        instruction = (
            f"將這份調查紀錄改寫為一篇流暢的「案件偵破報告書」（結局等級：{ending_label}）。"
            f"使用至少 15 句話，以第三人稱客觀敘事呈現偵探的搜查、問話、思緒推敲與最終指認過程。"
            f"只輸出報告書本文，不要加標題或其他說明。"
        )
        summary = ""
        for _ in range(3):
            gpt_in = f"{story}\n\n{instruction}"
            summary = self.gpt4.run_gpt(gpt_in, 2000)
            if summary:
                break
            story = story[:-100]
        if not summary:
            summary = story

        summary = re.sub(r"\n+", "\n", summary).strip()

        # 第二階段：核對原始紀錄與案件真相，修正幻覺與細節誤差
        truth_fact = (
            f"案件名稱：{self.case_truth.get('case_title', '')}\n"
            f"作案手法：{self.case_truth['method']}\n"
            f"犯案動機：{self.case_truth['motive']}"
        )
        revise_instruction = (
            "根據「調查紀錄事實」與「案件真相」，修正報告中與事實不符或過度腦補的細節。"
            "確保完整保留『最終結局』的收尾情節，並維持至少 15 句話。只輸出修正後的報告書本文，不要標題或其他說明、不要用列點方式呈現。"
        )
        revision = ""
        for _ in range(3):
            gpt_in = f"調查紀錄事實：\n{story}\n\n案件真相：\n{truth_fact}\n\n草稿報告：\n{summary}\n\n{revise_instruction}"
            revision = self.gpt4.run_gpt(gpt_in, 2000)
            if revision:
                break
            story = story[:-100]
        if not revision:
            revision = summary

        write_txt(self.summary_file, revision)
        input(f"\n\n=== 案件紀錄 ===\n{revision}\n\n（按換行結束遊戲）... ")
        return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_file", type=str, default="detective_config.json")
    arg = parser.parse_args()

    openai.api_key = input("OpenAI API Key: ").strip()

    config = Config(arg.config_file)
    game = Game(config)
    game.run_start()
    return


if __name__ == "__main__":
    main()
    sys.exit()