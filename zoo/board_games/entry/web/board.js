"use strict";

const files = "abcdefghi";
const goFiles = "ABCDEFGHJKLMNOPQRST";
const redPieces = ["", "帅", "仕", "相", "马", "车", "炮", "兵"];
const blackPieces = ["", "将", "士", "象", "馬", "車", "砲", "卒"];
const chessLabels = ["", "兵", "马", "象", "车", "后", "王"];
const chessImages = ["", "pawn", "knight", "bishop", "rook", "queen", "king"];
const promotionLabels = {q: "后", r: "车", b: "象", n: "马"};
const sideNames = {red: "红方", black: "黑方", white: "白方"};
const squares = document.getElementById("squares");
const boardElement = squares.closest(".board");
const statusElement = document.getElementById("status");
const opponent = document.getElementById("opponent");
const side = document.getElementById("side");
const start = document.getElementById("start");
const historyTable = document.getElementById("history");
const promotion = document.getElementById("promotion");
const pass = document.getElementById("pass");

let settings;
let game = null;
let selected = null;
let busy = false;
let error = "";

function drawLines() {
  const context = document.getElementById("lines").getContext("2d");
  const point = (column, row) => [40 + 80 * column, 40 + 80 * row];
  const line = (a, b) => {
    context.moveTo(...point(...a));
    context.lineTo(...point(...b));
  };
  context.strokeStyle = "#865531";
  context.lineWidth = 2.2;
  context.beginPath();
  for (let row = 0; row < 10; row++) line([0, row], [8, row]);
  for (let column = 0; column < 9; column++) {
    if (column === 0 || column === 8) {
      line([column, 0], [column, 9]);
    } else {
      line([column, 0], [column, 4]);
      line([column, 5], [column, 9]);
    }
  }
  for (const row of [0, 7]) {
    line([3, row], [5, row + 2]);
    line([5, row], [3, row + 2]);
  }
  context.stroke();
  context.beginPath();
  context.lineWidth = 1.6;
  const positions = [[1, 2], [7, 2], [1, 7], [7, 7]];
  for (const row of [3, 6]) {
    for (const column of [0, 2, 4, 6, 8]) positions.push([column, row]);
  }
  for (const [column, row] of positions) {
    const [x, y] = point(column, row);
    for (const dx of [-1, 1]) {
      if (column + dx < 0 || column + dx > 8) continue;
      for (const dy of [-1, 1]) {
        context.moveTo(x + 16 * dx, y + 6 * dy);
        context.lineTo(x + 6 * dx, y + 6 * dy);
        context.lineTo(x + 6 * dx, y + 16 * dy);
      }
    }
  }
  context.stroke();
  context.font = '30px "Noto Serif CJK SC", "STKaiti", serif';
  context.fillStyle = "#815732";
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText("楚 河", 196, 402);
  context.fillText("漢 界", 524, 402);
}

function drawChessboard() {
  const canvas = document.getElementById("lines");
  canvas.width = canvas.height = 800;
  const context = canvas.getContext("2d");
  for (let row = 0; row < 8; row++) {
    for (let column = 0; column < 8; column++) {
      context.fillStyle = (row + column) % 2 ? "#68907e" : "#e9e0c8";
      context.fillRect(column * 100, row * 100, 100, 100);
    }
  }
}

function drawGoBoard(size) {
  const canvas = document.getElementById("lines");
  canvas.width = canvas.height = 80 * size;
  const context = canvas.getContext("2d");
  const near = 40;
  const far = canvas.width - near;
  context.strokeStyle = "#805a38";
  context.fillStyle = context.strokeStyle;
  context.lineWidth = size === 19 ? 2.5 : 2;
  context.beginPath();
  for (let index = 0; index < size; index++) {
    const offset = 40 + 80 * index;
    context.moveTo(near, offset);
    context.lineTo(far, offset);
    context.moveTo(offset, near);
    context.lineTo(offset, far);
  }
  context.stroke();
  const stars = size === 19 ? [3, 9, 15] : [2, 6];
  const points = stars.flatMap(row => stars.map(column => [row, column]));
  if (size === 9) points.push([4, 4]);
  for (const [row, column] of points) {
    context.beginPath();
    context.arc(40 + 80 * column, 40 + 80 * row, size === 19 ? 10 : 5, 0, 2 * Math.PI);
    context.fill();
  }
}

async function request(url, data) {
  const options = data === undefined ? {} : {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify(data)
  };
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error);
  return result;
}

function renderHistory() {
  const rows = [];
  for (let index = 0; index < game.history.length; index += 2) {
    const row = document.createElement("tr");
    for (const item of [index / 2 + 1, game.history[index], game.history[index + 1] ?? ""]) {
      row.insertCell().textContent = item === "pass" ? "停一手" : item;
    }
    rows.push(row);
  }
  historyTable.replaceChildren(...rows);
  const scrollPanel = historyTable.closest(".moves");
  scrollPanel.scrollTop = scrollPanel.scrollHeight;
}

function render() {
  start.disabled = busy || opponent.options.length === 0;
  pass.disabled = busy || !game?.legal_moves.includes("pass");
  squares.setAttribute("aria-busy", String(busy));
  statusElement.classList.toggle("error", Boolean(error));
  if (!game) {
    statusElement.textContent = error || "正在加载棋局…";
    return;
  }
  const finished = game.winner === "draw" ? "和棋" : `${sideNames[game.winner]}胜`;
  statusElement.textContent = error || (busy ? "对手正在思考…" :
    game.winner ? finished : `${sideNames[game.player]}走棋 · 你执${sideNames[game.human]}`);

  const flipped = game.human === settings.colors[1];
  const ranks = game.board.length;
  const columns = game.board[0].length;
  const chess = settings.game === "chess";
  const go = settings.game.startsWith("go");
  boardElement.style.aspectRatio = `${columns} / ${ranks}`;
  squares.style.setProperty("--files", columns);
  squares.style.setProperty("--ranks", ranks);
  const legal = game.legal_moves;
  const lastMove = game.history.at(-1);
  const focus = document.activeElement?.dataset.square;
  const cells = [];
  for (let index = 0; index < ranks * columns; index++) {
    const visualRow = Math.floor(index / columns);
    const row = flipped ? visualRow : ranks - 1 - visualRow;
    const column = flipped ? columns - 1 - index % columns : index % columns;
    const coordinate = (go ? goFiles[column] : files[column]) + (row + (chess || go ? 1 : 0));
    const signed = game.board[row][column];
    const character = go ? (signed ? "棋子" : "") :
      chess ? chessLabels[Math.abs(signed)] : signed > 0 ? redPieces[signed] : blackPieces[-signed];
    const color = settings.colors[signed < 0 ? 1 : 0];
    const cell = document.createElement("button");
    cell.type = "button";
    cell.className = "square";
    cell.dataset.square = coordinate;
    cell.setAttribute("aria-pressed", String(selected === coordinate));
    cell.setAttribute("aria-label", character ? `${coordinate} ${sideNames[color]}${character}` : coordinate);
    cell.classList.toggle("selected", selected === coordinate);
    cell.classList.toggle("target", Boolean(selected && legal.some(move => move.startsWith(selected + coordinate))));
    cell.classList.toggle("playable", go ? legal.includes(coordinate) : legal.some(move => move.startsWith(coordinate)));
    cell.classList.toggle("recent", go ? lastMove === coordinate : (lastMove?.includes(coordinate) ?? false));
    if (character) {
      const piece = document.createElement(settings.piece_images ? "img" : "span");
      piece.className = `piece ${color}`;
      if (settings.piece_images) {
        piece.alt = "";
        piece.src = `pieces/${chessImages[Math.abs(signed)]}_${color}.png`;
      } else if (!go) {
        piece.textContent = character;
      }
      cell.append(piece);
    }
    cells.push(cell);
  }
  squares.replaceChildren(...cells);
  if (focus) cells.find(cell => cell.dataset.square === focus)?.focus();
  renderHistory();
}

async function newGame(event) {
  event?.preventDefault();
  if (busy) return;
  busy = true;
  error = "";
  render();
  try {
    const seed = (Date.now() ^ Math.floor(Math.random() * 1e9)) >>> 0;
    game = await request("api/games", {opponent: opponent.value, side: side.value, seed});
    selected = null;
  } catch (failure) {
    error = failure.message;
  } finally {
    busy = false;
    render();
  }
}

async function selectSquare(event) {
  if (busy || !game || game.winner) return;
  const coordinate = event.target.closest(".square")?.dataset.square;
  if (!coordinate) return;
  if (settings.game.startsWith("go")) {
    if (game.legal_moves.includes(coordinate)) await submitMove(coordinate);
    return;
  }
  const moves = selected ? game.legal_moves.filter(move => move.startsWith(selected + coordinate)) : [];
  if (moves.length === 0) {
    selected = selected !== coordinate && game.legal_moves.some(item => item.startsWith(coordinate)) ?
      coordinate : null;
    render();
    return;
  }
  if (moves.length === 1) {
    await submitMove(moves[0]);
  } else {
    const buttons = moves.map(move => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "secondary";
      button.textContent = promotionLabels[move.at(-1)];
      button.addEventListener("click", () => {
        promotion.close();
        submitMove(move);
      });
      return button;
    });
    document.getElementById("promotion-options").replaceChildren(...buttons);
    promotion.showModal();
  }
}

async function submitMove(move) {
  busy = true;
  error = "";
  selected = null;
  render();
  try {
    game = await request(`api/games/${game.id}/move`, {move, ply: game.history.length});
  } catch (failure) {
    error = failure.message;
    game = await request(`api/games/${game.id}`).catch(() => game);
  } finally {
    busy = false;
    render();
  }
}

async function init() {
  document.getElementById("new-game").addEventListener("submit", newGame);
  pass.addEventListener("click", () => submitMove("pass"));
  squares.addEventListener("click", selectSquare);
  squares.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      selected = null;
      render();
    }
  });
  try {
    settings = await request("api/options");
    document.title = `${settings.title} · LightZero`;
    document.getElementById("game-title").textContent = settings.title;
    const go = settings.game.startsWith("go");
    boardElement.dataset.game = go ? "go" : settings.game;
    pass.hidden = !go;
    if (go) {
      drawGoBoard(Number(settings.game.slice(2)));
    } else if (settings.game === "chess") {
      drawChessboard();
    } else {
      drawLines();
    }
    for (const color of settings.colors) side.append(new Option(sideNames[color], color));
    document.getElementById("first-side").textContent = sideNames[settings.colors[0]];
    document.getElementById("second-side").textContent = sideNames[settings.colors[1]];
    const addGroup = (label, entries) => {
      if (entries.length === 0) return;
      const group = document.createElement("optgroup");
      group.label = label;
      for (const entry of entries) group.append(new Option(entry.label, entry.id));
      opponent.append(group);
    };
    addGroup("内置 Bot", settings.bots);
    addGroup("训练模型", settings.checkpoints);
    opponent.value = "easy";
    await newGame();
  } catch (failure) {
    error = failure.message;
    render();
  }
}

init();
