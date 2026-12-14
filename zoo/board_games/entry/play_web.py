"""Play a board game in the browser against a built-in bot or a checkpoint."""

import argparse
from collections import OrderedDict
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
from typing import Dict, Optional
from urllib.parse import urlsplit
from uuid import uuid4

from zoo.board_games.training import CHECKPOINT_ALGORITHMS, GAME_SPECS, make_game_env

from .checkpoint_player import CheckpointPlayer

_BUILTINS = {'random': '随机', 'easy': '初级', 'medium': '中级', 'hard': '高级'}
_STATIC = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/style.css': ('style.css', 'text/css; charset=utf-8'),
    '/board.js': ('board.js', 'text/javascript; charset=utf-8'),
}
_MAX_GAMES = 8
_CHESS_PIECES = Path(__file__).parents[1] / 'chess' / 'envs' / 'img'


class GameError(ValueError):
    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Checkpoint:
    algorithm: str
    path: Path


class Game:
    def __init__(
        self, game: str, opponent: str, side: str, seed: int, model: Optional[CheckpointPlayer], slot: int,
    ) -> None:
        self.spec = GAME_SPECS[game]
        self.opponent, self.side = opponent, side
        self.slot, self.model = slot, model
        self.history = []
        self.env = make_game_env(game, dict(bot_difficulty=opponent if model is None else 'random'))
        self.env.seed(seed)
        self.observation = self.env.reset()
        if model is not None:
            model.reset(slot)
        if side == self.spec.colors[1]:
            self._opponent_move()

    def _step(self, action: int) -> None:
        move = self.env.action_to_string(action)
        self.observation = self.env.step(action).obs
        self.history.append(move)

    def _opponent_move(self) -> None:
        if self.model is None:
            action = self.env.bot_action()
        else:
            action = self.model.actions({self.slot: self.observation})[self.slot]
        self._step(action)

    def play(self, move: str, ply: int) -> None:
        done, _ = self.env.get_done_winner()
        if done or ply != len(self.history) or self.spec.side(self.env.current_player) != self.side:
            raise GameError('棋局状态已变化，请刷新后重试。', HTTPStatus.CONFLICT)
        actions = {self.env.action_to_string(action): action for action in self.env.legal_actions}
        if move not in actions:
            raise GameError('这步棋不合法。')

        previous_env, previous_observation = self.env, self.observation
        self.env = self.env.clone()
        try:
            self._step(actions[move])
            if not self.env.get_done_winner()[0]:
                self._opponent_move()
        except Exception:
            self.env, self.observation = previous_env, previous_observation
            del self.history[ply:]
            if self.model is not None:
                self.model.reset(self.slot)
            raise

    def snapshot(self, game_id: str) -> dict:
        done, winner = self.env.get_done_winner()
        return dict(
            id=game_id,
            board=self.env.board_matrix().tolist(),
            player=self.spec.side(self.env.current_player),
            human=self.side,
            opponent=self.opponent,
            winner=self.spec.side(winner) if done else None,
            history=list(self.history),
            legal_moves=[] if done else [self.env.action_to_string(action) for action in self.env.legal_actions],
        )


class Games:
    def __init__(self, game: str, checkpoints: Dict[str, Checkpoint], simulations: int, device: str) -> None:
        self.game = game
        self.spec = GAME_SPECS[game]
        self.checkpoints = checkpoints
        self.simulations, self.device = simulations, device
        self.models: Dict[str, CheckpointPlayer] = {}
        self.games: OrderedDict[str, Game] = OrderedDict()
        self.lock = Lock()

    def options(self) -> dict:
        return dict(
            game=self.game,
            title=self.spec.title,
            colors=self.spec.colors,
            piece_images=self.game == 'chess',
            bots=[dict(id=key, label=label) for key, label in _BUILTINS.items()],
            checkpoints=[
                dict(id=key, label=f'{checkpoint.algorithm} #{index}')
                for index, (key, checkpoint) in enumerate(self.checkpoints.items(), start=1)
            ],
        )

    def create(self, data: dict) -> dict:
        opponent, side, seed = data.get('opponent'), data.get('side'), data.get('seed', 0)
        if not isinstance(opponent, str) or opponent not in (*_BUILTINS, *self.checkpoints):
            raise GameError('请选择有效的对手。')
        if side not in self.spec.colors or type(seed) is not int or seed < 0:
            raise GameError('请选择有效的一方，并提供非负整数种子。')

        with self.lock:
            model = self.models.get(opponent)
            if model is None and opponent in self.checkpoints:
                checkpoint = self.checkpoints[opponent]
                model = CheckpointPlayer(
                    checkpoint.algorithm, checkpoint.path, slots=_MAX_GAMES, game=self.game,
                    simulations=self.simulations, device=self.device,
                )
                self.models[opponent] = model
            if len(self.games) == _MAX_GAMES:
                self.games.popitem(last=False)
            occupied = {game.slot for game in self.games.values()}
            slot = next(index for index in range(_MAX_GAMES) if index not in occupied)
            game = Game(self.game, opponent, side, seed, model, slot)
            game_id = uuid4().hex
            self.games[game_id] = game
            return game.snapshot(game_id)

    def access(self, game_id: str, data: Optional[dict] = None) -> dict:
        with self.lock:
            game = self.games.get(game_id)
            if game is None:
                raise GameError('找不到这局棋，请开始新对局。', HTTPStatus.NOT_FOUND)
            self.games.move_to_end(game_id)
            if data is not None:
                move, ply = data.get('move'), data.get('ply')
                if not isinstance(move, str) or type(ply) is not int:
                    raise GameError('请提供合法着法和当前走棋步数。')
                game.play(move, ply)
            return game.snapshot(game_id)


def _handler(games: Games):
    web_dir = Path(__file__).with_name('web')
    static = {route: (web_dir / name, mime) for route, (name, mime) in _STATIC.items()}
    if games.game == 'chess':
        for piece in ('pawn', 'knight', 'bishop', 'rook', 'queen', 'king'):
            for color in ('white', 'black'):
                name = f'{piece}_{color}.png'
                static[f'/pieces/{name}'] = (_CHESS_PIECES / name, 'image/png')

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: HTTPStatus, mime: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'public, max-age=3600' if mime == 'image/png' else 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers()
            self.wfile.write(data)

        def _json(self, status: HTTPStatus, data: dict) -> None:
            self._send(status, 'application/json; charset=utf-8', json.dumps(data, ensure_ascii=False).encode())

        def _request_json(self) -> dict:
            if self.headers.get_content_type() != 'application/json':
                raise GameError('请求必须使用 JSON。', HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 1 <= size <= 4096:
                    raise ValueError
                data = json.loads(self.rfile.read(size))
            except (ValueError, UnicodeError) as error:
                raise GameError('请求内容无效。') from error
            if not isinstance(data, dict):
                raise GameError('请求必须是 JSON 对象。')
            return data

        def _dispatch(self, post: bool = False) -> None:
            path = urlsplit(self.path).path
            parts = path.strip('/').split('/')
            try:
                if not post and path in static:
                    file, mime = static[path]
                    self._send(HTTPStatus.OK, mime, file.read_bytes())
                elif not post and path == '/api/options':
                    self._json(HTTPStatus.OK, games.options())
                elif post and path == '/api/games':
                    self._json(HTTPStatus.CREATED, games.create(self._request_json()))
                elif not post and parts[:2] == ['api', 'games'] and len(parts) == 3:
                    self._json(HTTPStatus.OK, games.access(parts[2]))
                elif post and parts[:2] == ['api', 'games'] and len(parts) == 4 and parts[3] == 'move':
                    self._json(HTTPStatus.OK, games.access(parts[2], self._request_json()))
                else:
                    self._json(HTTPStatus.NOT_FOUND, dict(error='找不到这个页面。'))
            except GameError as error:
                self._json(error.status, dict(error=str(error)))
            except Exception as error:
                self.log_error('%s', error)
                self._json(HTTPStatus.INTERNAL_SERVER_ERROR, dict(error='对局暂时无法继续，请查看终端日志。'))

        def do_GET(self) -> None:
            self._dispatch()

        def do_POST(self) -> None:
            self._dispatch(post=True)

    return Handler


def _checkpoint(value: str) -> Checkpoint:
    algorithm, separator, raw_path = value.partition('=')
    if not separator or algorithm not in CHECKPOINT_ALGORITHMS or not raw_path:
        raise argparse.ArgumentTypeError('use muzero=PATH or unizero=PATH')
    path = Path(raw_path).expanduser().resolve()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f'checkpoint not found: {path}')
    return Checkpoint(algorithm, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('game', choices=GAME_SPECS)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int)
    parser.add_argument('--checkpoint', type=_checkpoint, action='append', default=[], metavar='ALGORITHM=PATH')
    parser.add_argument('--simulations', type=int, default=12)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.simulations < 1:
        parser.error('--simulations must be positive')
    checkpoints = {f'model-{index}': checkpoint for index, checkpoint in enumerate(args.checkpoint)}
    games = Games(args.game, checkpoints, args.simulations, args.device)
    port = args.port if args.port is not None else games.spec.port
    with ThreadingHTTPServer((args.host, port), _handler(games)) as server:
        print(f'LightZero {games.spec.title} at http://{args.host}:{server.server_port}', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
