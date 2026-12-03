"use strict";

const files = "abcdefghi";
const redPieces = ["", "帅", "仕", "相", "马", "车", "炮", "兵"];
const blackPieces = ["", "将", "士", "象", "馬", "車", "砲", "卒"];
const sideNames = {red: "红方", black: "黑方"};
const squares = document.getElementById("squares");
const statusElement = document.getElementById("status");
const opponent = document.getElementById("opponent");
const side = document.getElementById("side");
const start = document.getElementById("start");
const historyTable = document.getElementById("history");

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
      row.insertCell().textContent = item;
    }
    rows.push(row);
  }
  historyTable.replaceChildren(...rows);
  const scrollPanel = historyTable.closest(".moves");
  scrollPanel.scrollTop = scrollPanel.scrollHeight;
}

function render() {
  start.disabled = busy || opponent.options.length === 0;
  squares.setAttribute("aria-busy", String(busy));
  statusElement.classList.toggle("error", Boolean(error));
  if (!game) {
    statusElement.textContent = error || "正在加载棋局…";
    return;
  }
  const finished = game.winner === "draw" ? "和棋" : `${sideNames[game.winner]}胜`;
  statusElement.textContent = error || (busy ? "对手正在思考…" :
    game.winner ? finished : `${sideNames[game.player]}走棋 · 你执${sideNames[game.human]}`);

  const flipped = game.human === "black";
  const legal = game.legal_moves;
  const lastMove = game.history.at(-1);
  const focus = document.activeElement?.dataset.square;
  const cells = [];
  for (let index = 0; index < 90; index++) {
    const visualRow = Math.floor(index / 9);
    const row = flipped ? visualRow : 9 - visualRow;
    const column = flipped ? 8 - index % 9 : index % 9;
    const coordinate = files[column] + row;
    const signed = game.board[row][column];
    const character = signed > 0 ? redPieces[signed] : blackPieces[-signed];
    const cell = document.createElement("button");
    cell.type = "button";
    cell.className = "square";
    cell.dataset.square = coordinate;
    cell.setAttribute("aria-pressed", String(selected === coordinate));
    cell.setAttribute("aria-label", character ? `${coordinate} ${signed > 0 ? "红" : "黑"}${character}` : coordinate);
    cell.classList.toggle("selected", selected === coordinate);
    cell.classList.toggle("target", Boolean(selected && legal.includes(selected + coordinate)));
    cell.classList.toggle("playable", legal.some(move => move.startsWith(coordinate)));
    cell.classList.toggle("recent", lastMove?.includes(coordinate) ?? false);
    if (character) {
      const piece = document.createElement("span");
      piece.className = signed > 0 ? "piece red" : "piece black";
      piece.textContent = character;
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
  const move = selected && selected + coordinate;
  if (!move || !game.legal_moves.includes(move)) {
    selected = selected !== coordinate && game.legal_moves.some(item => item.startsWith(coordinate)) ?
      coordinate : null;
    render();
    return;
  }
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
  drawLines();
  document.getElementById("new-game").addEventListener("submit", newGame);
  squares.addEventListener("click", selectSquare);
  squares.addEventListener("keydown", event => {
    if (event.key === "Escape") {
      selected = null;
      render();
    }
  });
  try {
    const options = await request("api/options");
    const addGroup = (label, entries) => {
      if (entries.length === 0) return;
      const group = document.createElement("optgroup");
      group.label = label;
      for (const entry of entries) group.append(new Option(entry.label, entry.id));
      opponent.append(group);
    };
    addGroup("内置 Bot", options.bots);
    addGroup("训练模型", options.checkpoints);
    opponent.value = "easy";
    await newGame();
  } catch (failure) {
    error = failure.message;
    render();
  }
}

init();
