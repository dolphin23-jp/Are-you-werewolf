import { useId } from "react";
import type { RoleName } from "../../api/types";

type Emblem = RoleName | "draw";

function Insignia({ emblem }: { emblem: Emblem }) {
  const dark = "#101727", gold = "#efc482", ivory = "#fff1c9";
  const sides = [-1, 1];
  switch (emblem) {
    case "werewolf":
      return <>
        <path fill={dark} stroke={gold} d="M0 -40 -20 -36 -53 -57 -49 -15 -60 6 -46 1 -55 25 -38 17 -35 34 -25 31 0 60 25 31 35 34 38 17 55 25 46 1 60 6 49 -15 53 -57 20 -36Z" />
        {sides.map((s) => <g key={s} transform={"scale(" + s + " 1)"}>
          <path fill={gold} d="M0 -37 20 -32 50 -53 43 -14 52 -3 35 -10 40 -18 44 -42 22 -20 5 -16 0 -24Z" />
          <path fill="#667896" d="M0 -34 21 -28 7 -18 0 -26ZM24 -21 41 -37 36 -17 30 -12Z" />
          <path fill={ivory} d="M6 -11 34 -20 23 -7 11 -2 17 16 0 26 7 14Z" />
          <path fill={gold} d="M11 3 29 -4 40 -1 27 5 40 11 22 12 27 24 14 17Z" />
          <path fill="#63718a" d="M17 14 33 16 26 20 31 26 18 24 0 53 0 37 12 32Z" />
          <path fill={dark} d="M8 -10 32 -17 20 -1 11 0Z" />
          <path fill="#ffd671" className="crest-light" d="M11 -7 26 -13 19 -4 14 -3Z" />
          <path fill={ivory} d="M0 7 13 23 8 32 0 36 0 33 5 28 6 24 0 23Z" />
        </g>)}
        <path fill={ivory} d="M0 -30 4 -19 0 -7 -4 -19Z" />
      </>;
    case "fox":
      return <>
        <path fill={ivory} stroke={gold} d="M0 -38Q11 -38 19 -31L49 -58Q51 -39 39 -15Q48 5 27 17L5 48Q0 55 -5 48L-27 17Q-48 5 -39 -15Q-51 -39 -49 -58L-19 -31Q-11 -38 0 -38Z" />
        {sides.map(s => <g key={s} transform={"scale(" + s + " 1)"}>
          <path fill="#b03547" d="M24 -26 46 -51 35 -14ZM9 -16Q18 -29 31 -16Q18 -19 9 -16M15 17Q38 -3 38 4L18 25 24 13Z" />
          <path fill={dark} d="M7 4Q19 -12 34 -10Q22 8 7 4Z" />
          <path fill="#e88751" d="M14 1Q17 -5 26 -6L20 0Z" />
          <path className="crest-light" fill="#ccadff" d="M43 46C26 28 62 14 54 2Q74 19 55 34Q43 43 49 52Z" />
        </g>)}
        <path fill="#b03547" d="M0 -36 6 -22 0 -5 -6 -22Z" />
        <path fill={dark} d="M-7 33Q0 29 7 33L0 40Z" />
      </>;
    case "villager":
      return <>
        <g stroke={gold} fill={dark} strokeWidth="3">
          <circle cx="0" cy="-44" r="12" />
          <path d="M-32 -13 -10 -35H10L32 -13 23 33 30 43H-30L-23 33Z" />
          <path fill="#8a4630" d="M-25 -10H25L18 29H-18Z" />
          <path d="M-36 -14H36M-21 34H21M-12 -35H12M-18 48H18M-11 -11 -8 28M11 -11 8 28" />
        </g>
        <path className="crest-light" fill="#ffcc6b" d="M-2 -19C7 -6 -19 1 -16 14C-13 32 19 29 16 9L10 0 8 11Q9 -12 -2 -19" />
        <path fill={ivory} d="M0 1Q0 8 -6 12C-16 26 12 30 8 15Z" />
        <path fill={gold} d="M-10 -29 -24 -18H-16L-6 -29ZM-21 38H22L25 42H-25Z" />
      </>;
    case "seer":
      return <>
        <circle r="39" cy="-8" fill="#2a315f" stroke={gold} strokeWidth="3" />
        <path fill="none" stroke={ivory} strokeWidth="3" d="M-32 -8A31 31 0 0 1 -11 -38M16 20Q24 17 29 7" />
        <path fill={dark} stroke={gold} d="M-31 -6Q0 -37 31 -6Q0 24 -31 -6Z" />
        <circle r="13" cy="-6" fill="#95dfef" />
        <path fill={dark} d="M0 -19Q-12 -5 0 7Q12 -5 0 -19" />
        <circle className="crest-light" r="4" cx="-6" cy="-11" fill={ivory} />
        <path fill={gold} d="M-35 20Q0 52 35 20L22 37 13 38 27 46H-27L-13 38 -22 37ZM-32 50H32V55H-32Z" />
        <path fill={ivory} d="M25 -52 28 -38 41 -35 28 -32 25 -20 22 -32 10 -35 22 -38Z" />
      </>;
    case "medium":
      return <>
        <path fill="#94dfea" stroke={ivory} strokeWidth="2" d="M1 52C-53 43 -45 -2 -25 -23Q-31 -4 -19 -1C-27 -25 17 -40 7 -58C35 -36 4 -17 23 -7Q27 -5 33 -19C48 17 41 37 1 52Z" />
        <path fill="#4776a6" d="M-5 44Q-38 29 -24 0L-13 6Q-21 -4 8 -30Q1 -7 23 5L31 1Q37 28 -5 44" />
        <path fill={dark} d="M-11 30V22C-32 17 -22 -10 0 -10C22 -10 32 17 11 22V30H6V24H3V30H-3V24H-6V30Z" />
        <path className="crest-light" fill={ivory} d="M-16 5 -5 9Q-6 20 -16 13ZM16 5 5 9Q6 20 16 13Z" />
        <path stroke={gold} strokeWidth="2" fill="none" d="M-46 4Q-43 43 0 56Q43 43 46 4" />
      </>;
    case "hunter":
      return <>
        {sides.map(s => <g key={s} transform={"rotate(" + 45 * s + ")"} stroke={gold} strokeWidth="3">
          <path d="M0 -60V62M-7 44V55L0 61 7 55V44M-7 38 0 44 7 38" fill="none" />
          <path fill={ivory} d="M0 -65 -7 -49 0 -52 7 -49Z" />
        </g>)}
        <path fill={dark} stroke={gold} strokeWidth="3" d="M0 -46Q15 -33 41 -31Q45 31 0 53Q-45 31 -41 -31Q-15 -33 0 -46Z" />
        <path fill="#466985" d="M0 -38Q12 -28 34 -25Q31 28 0 44Q-31 28 -34 -25Q-12 -28 0 -38Z" />
        <path fill="#192b40" d="M0 -38Q12 -28 34 -25Q31 28 0 44Z" />
        <path fill={gold} d="M0 -31 6 -6 27 -1 6 5 0 36 -6 5 -27 -1 -6 -6Z" />
        <path className="crest-light" fill={ivory} d="M0 -16 4 -1 0 16 -4 -1Z" />
      </>;
    case "madman":
      return <>
        <path fill={ivory} stroke={gold} strokeWidth="2" d="M-40 -37Q0 -19 40 -37L33 12Q28 33 0 49Q-28 33 -33 12Z" />
        <path fill="#92384d" d="M0 -27Q20 -25 39 -36L32 13Q24 35 0 48Z" />
        <path fill={dark} d="M-24 -26 -12 -9 -18 11 -28 -9ZM-30 -15Q-16 -18 -6 -4Q-25 3 -30 -15ZM30 -15Q16 -18 6 -4Q25 3 30 -15ZM-21 9Q0 29 21 9Q0 50 -21 9Z" />
        <path fill={gold} d="M0 -54 6 -41 0 -28 -6 -41ZM17 -2 22 5 17 12 12 5Z" />
        <circle className="crest-light" fill={ivory} cx="19" cy="-9" r="3" />
      </>;
    case "freemason":
      return <>{sides.map(s => <g key={s} transform={"rotate(" + 40 * s + ")"} stroke={s < 0 ? gold : "#c8dffb"} strokeWidth="6" fill={dark}>
        <path d="M0 -19V54M0 35H13V31M0 49H13V45" fill="none" />
        <circle cy="-34" r="16" />
        <path strokeWidth="3" d="M0 -41 -6 -34 0 -27 6 -34Z" />
      </g>)}
        <path fill={gold} stroke={dark} strokeWidth="2" d="M0 -16 11 0 0 16 -11 0Z" />
        <path className="crest-light" fill={ivory} d="M0 -9 5 0 0 9 -5 0Z" />
      </>;
    case "draw":
      return <>
        <path fill="none" stroke={gold} strokeWidth="4" d="M0 -46V41M-27 45H27M-15 38H15M-42 -21Q-28 -26 0 -23Q28 -26 42 -21" />
        <path fill={ivory} d="M0 -57 8 -43 0 -29 -8 -43Z" />
        {sides.map(s => <g key={s} transform={"translate(" + 34 * s + " 0)"}>
          <path fill="none" stroke={gold} strokeWidth="2" d="M-19 14 0 -22 19 14Z" />
          <path fill={s < 0 ? gold : "#b4dcff"} d="M-22 14Q0 45 22 14Z" />
        </g>)}
      </>;
  }
}

export function MoonCrest({ emblem }: { emblem: Emblem }) {
  const id = useId();
  return (
    <svg className="moon-crest" data-emblem={emblem} aria-hidden="true" viewBox="-160 -88 320 176" fill="none" strokeLinejoin="round">
      <defs>
        <radialGradient id={id} cx="50%" cy="40%" r="60%">
          <stop stopColor="var(--crest-sky)" />
          <stop offset="1" stopColor="#101725" />
        </radialGradient>
      </defs>
      <circle r="68" stroke="currentColor" fill={"url(#" + id + ")"} />
      <circle className="crest-orbit" r="75" stroke="currentColor" opacity=".7" strokeDasharray="27 2 1.5 2" />
      <g className="crest-rays" stroke="currentColor">
        {Array.from({ length: 32 }, (_, i) => <path key={i} transform={"rotate(" + i * 11.25 + ")"} d={i % 2 ? "M0 -70V-73" : "M0 -70V-80"} />)}
      </g>
      {[-1, 1].map(s => <g key={s} transform={"scale(" + s + " 1)"}>
        <path stroke="currentColor" opacity=".7" d="M77 0H155M73 6H123M80 -6H107M48 58Q68 45 98 45M55 -50Q68 -40 120 -40" />
        <path fill="currentColor" d="M90 0 104 -6 118 0 104 6ZM125 0 129 -3 133 0 129 3ZM148 0 152 -3 156 0 152 3Z" />
        <g className="crest-stars" fill="currentColor">
          <path d="M97 -65 99 -54 107 -52 99 -50 97 -39 95 -50 87 -52 95 -54ZM125 11 127 20 135 22 127 24 125 33 123 24 115 22 123 20Z" />
          {[[88, 30], [110, 41], [133, -34], [117, -19], [72, -56], [79, 58]].map(([x, y]) => <circle key={x} cx={x} cy={y} r="1.4" />)}
        </g>
      </g>)}
      <g className="crest-emblem"><Insignia emblem={emblem} /></g>
    </svg>
  );
}
